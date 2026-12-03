"""Complete synchronous CSI through LFM hidden states to a robust, iterative beam solver."""
import math
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from d2d_beamforming.simulation import TX_POWER
from d2d_inkling.schema import ModelConfig
from d2d_inkling.small_backbone import SmallBackbone
from .learned_spec import dictionary,calibration_path,feature_count
from .learned_projection import DirectionCorrection
from .learned_sphere import Sphere
from .learned_forecast import RefinedForecast,table
from .learned_sample import SampledRefinement


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def unit(x):
    out = x / norm(x).clamp_min(1e-20)
    first = torch.zeros_like(x)
    first[...,0] = 1
    return torch.where(norm(x)>1e-20,out,first)


def ar(x, order, ridge, backward=False):
    """Per-link shared-port temporal recurrence. x is [B,R,T,K,P]."""
    if order==0:
        return x[...,-1,:]
    windows = x.unfold(-2,order+1,1).flatten(-3,-2)
    if backward:
        windows = torch.cat([windows,windows.flip((-1,)).conj()],dim=-2)
    design = windows[...,:-1].to(torch.complex128)
    response = windows[...,-1:].to(design.dtype)
    gram = design.mH @ design
    scale = gram.diagonal(dim1=-2,dim2=-1).real.mean(-1).clamp_min(1e-18)
    coeff = torch.linalg.solve(gram + (ridge*scale)[...,None,None]*torch.eye(order,device=x.device),
                               design.mH @ response)
    pred = (x[...,-order:,:].transpose(-1,-2).to(coeff.dtype) @ coeff).squeeze(-1)
    return (pred * (2/norm(pred).clamp_min(1e-12)).clamp_max(1)).to(x.dtype)


K = 8
ORDERS = dictionary(K)
FEATURES = feature_count(K)
DIGITS = 4


def numeric_features(h, weights, noise,forecast=None):
    """The full normalized chronological complex history and a causal forecast dictionary."""
    if h.ndim!=5 or h.shape[2:]!=(8,8,4) or not torch.is_complex(h):
        raise ValueError("Expected full [B,K,8,8,4] complex history")
    x = h.permute(0,2,3,1,4)
    amp = norm(x).amax(-2).clamp_min(1e-20)
    x = x/amp[...,None,:]
    if forecast is None:
        pred = torch.stack([ar(x,*spec) for spec in dictionary(h.shape[1])],dim=-2)
        ids = torch.eye(8,device=h.device)[None,:,:,None].expand(len(x),-1,-1,-1)
    else:
        pred,group=forecast(x,ar)
        ids=group.unsqueeze(-1)/64.
    rows = torch.cat([x,pred],dim=-2)
    ri = torch.view_as_real(rows).flatten(-3)
    scaled = amp*torch.sqrt(TX_POWER/noise).view(-1,1,1,1)
    gain = torch.log1p(scaled)/8
    wr = weights[:,:,None,None].expand(-1,-1,8,-1)
    wt = weights[:,None,:,None].expand(-1,8,-1,-1)
    return torch.cat([ri,gain,wr/4,wt/4,ids],dim=-1)


class NumericalTokens(nn.Module):
    """One numerical residual token and one trainable context token per link."""
    def __init__(self, width, features=FEATURES):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(features,128),nn.GELU(),nn.Linear(128,width))
        self.width = width
        self.register_buffer("place",torch.tensor([4096,256,16,1]),persistent=False)

    def forward(self,f):
        # Fixed-point digits and a reference coordinate survive BF16 residual/normalization.
        integer = torch.round((f+2)*8192).clamp(0,65535).long()
        digits = ((integer[...,None]//self.place)%16).to(f.dtype) - 8
        one = torch.ones_like(f[...,:1])
        code = torch.cat([digits.flatten(-2),one*8],-1)
        code = F.pad(code,(0,self.width-code.shape[-1]))*256
        ctx = self.context(f)*.06
        return torch.stack([code,ctx],dim=3).flatten(1,3)


def decode(hidden, final_norm, features=FEATURES):
    z = hidden[:,::2,:features*DIGITS+1]/final_norm[:features*DIGITS+1]
    v = z[...,:-1]/z[...,-1:].clamp_min(1e-10)*8
    digits = (v.reshape(*v.shape[:-1],features,DIGITS)+8).round().clamp(0,15)
    code = ((digits[...,0]*16 + digits[...,1])*16+digits[...,2])*16+digits[...,3]
    return (code/8192-2).reshape(-1,8,8,features)


def sphere_update(a,b):
    """Unit-norm quadratic minimizer, differentiable through the shifted solve."""
    with torch.no_grad():
        lam,u = torch.linalg.eigh(a)
        diff = (lam-lam[...,:1]).clamp_min(0)
        bp = (u.mH @ b.unsqueeze(-1)).squeeze(-1)
        energy = bp.abs().square()
        high = norm(b).clamp_min(1e-15)
        low = torch.zeros_like(high)
        for _ in range(26):
            mid = (low+high)*.5
            greater = (energy/(diff+mid).clamp_min(1e-28).square()).sum(-1,keepdim=True)>1
            low = torch.where(greater,mid,low)
            high = torch.where(greater,high,mid)
        ridge = (high-lam[...,:1]) + 2e-12*(1+lam[...,-1:])
    mat = a + ridge[...,None]*torch.eye(4,device=a.device)
    v = torch.linalg.solve(mat,b.unsqueeze(-1)).squeeze(-1)
    return unit(v)


def rate_terms(q,mean,w,weight):
    """Noise-normalized row channels, unit beams. Accept any number of starts."""
    qv = torch.einsum("brtij,bstj->bsrti",q,w)
    power = torch.einsum("bsti,bsrti->bsrt",w.conj(),qv).real.clamp_min(0)
    idx = torch.arange(8,device=w.device)
    row = mean[:,idx,idx]
    rx = torch.einsum("bti,bsti->bst",row,w)
    sig = rx.abs().square()
    d = (1+power.sum(-1)-sig).clamp_min(1.)
    value = (weight[:,None]*torch.log1p(sig/d)).sum(-1)
    return value,weight[:,None]*sig/(d*(d+sig)),weight[:,None]*rx/d


def refine(q,mean,weight,w,steps,implicit=False):
    idx = torch.arange(8,device=w.device)
    value,price,drive = rate_terms(q,mean,w,weight)
    for _ in range(steps):
        a = torch.einsum("bsr,brtij->bstij",price.to(q.dtype),q)
        b = drive[...,None]*mean[:,None,idx,idx].conj()
        proposal = Sphere.apply(a,b) if implicit else sphere_update(a,b)
        trial = unit(3*proposal-2*w)
        options = torch.cat([w,proposal,trial],dim=1)
        scores,p,d = rate_terms(q,mean,options,weight)
        n = w.shape[1]
        choice = scores.reshape(len(w),3,n).argmax(1)*n+torch.arange(n,device=w.device)
        batch = torch.arange(len(w),device=w.device)[:,None]
        w,value,price,drive = options[batch,choice],scores[batch,choice],p[batch,choice],d[batch,choice]
    return w,value


def protected_starts(q,mu,weight,top,differentiate=False):
    """Choose protected subsets by the same moment objective as refinement."""
    with torch.no_grad():
        ids=torch.arange(8,device=q.device)
        masks=tuple(sub for size in (2,3,4,5) for sub in combinations(range(8),size))
        mask=torch.tensor([[i in sub for i in range(8)] for sub in masks],device=q.device)
        cross=q.clone()
        cross[:,ids,ids]=0
        direct=mu[:,None,ids,ids].conj()
        all_w,all_scores=[],[]
        for subset in mask.split(32):
            a=torch.einsum("bsr,brtij->bstij",(weight[:,None]*subset).to(q.dtype),cross)
            eigen,vec=torch.linalg.eigh(a)
            coef=vec.mH@direct.unsqueeze(-1)
            matched=unit((vec@(coef/(1+eigen.clamp_min(0).unsqueeze(-1)))).squeeze(-1))
            null=torch.where(subset[None,:,:,None],matched,vec[...,0])
            candidates=torch.stack([matched,null],dim=2).flatten(1,2)
            all_w.append(candidates)
            all_scores.append(rate_terms(q,mu,candidates,weight)[0])
        selection=torch.cat(all_scores,dim=1).topk(top,dim=1).indices
        chosen=torch.cat(all_w,dim=1)[torch.arange(len(q),device=q.device)[:,None],selection]
    if not differentiate or not torch.is_grad_enabled():
        return chosen
    selected_mask=mask[selection//2]
    cross=q.masked_fill(torch.eye(8,dtype=torch.bool,device=q.device)[None,:,:,None,None],0)
    a=torch.einsum("bsr,brtij->bstij",(weight[:,None]*selected_mask).to(q.dtype),cross)
    direct=mu[:,None,ids,ids].conj()
    matched=unit(torch.linalg.solve(a+torch.eye(4,device=q.device),direct.unsqueeze(-1)).squeeze(-1))
    with torch.no_grad():
        eigen,vec=torch.linalg.eigh(a)
        gap=(eigen-eigen[...,:1]).clamp_min(0)
        floor=eigen.abs().amax(-1,keepdim=True).clamp_min(1)*1e-8
        inv=torch.where(gap>floor,1/gap.clamp_min(floor),0.)
        inv=(vec*inv.unsqueeze(-2))@vec.mH
    tangent=(inv@(a-a.detach())@chosen.unsqueeze(-1)).squeeze(-1)
    use_match=selected_mask|(selection%2==0)[...,None]
    return torch.where(use_match[...,None],matched,chosen-tangent)


class HiddenSolver(nn.Module):
    def __init__(self, hidden, final_norm,risk,k,projection=False,implicit=False,enhanced=False,samples=0):
        super().__init__()
        self.register_buffer("final_norm",final_norm.float().detach().clone())
        self.read = nn.Sequential(nn.Linear(hidden,96),nn.LayerNorm(96),nn.GELU())
        self.k=k
        self.implicit=implicit
        self.enhanced=enhanced
        self.sampled=SampledRefinement(samples) if samples else None
        self.features=feature_count(k)
        self.orders=dictionary(k)
        self.physical = nn.Sequential(nn.Linear(self.features+96,160),nn.GELU(),nn.Linear(160,64),nn.GELU())
        self.predict = nn.Linear(64,len(ORDERS)+8+2)
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)
        with torch.no_grad():
            self.predict.bias[0]=5.
        self.eps = 1e-12
        calibration=table(k) if enhanced else calibration_path(k,risk)
        self.risk=risk and k>1
        self.innovation=nn.Linear(64,4)
        nn.init.zeros_(self.innovation.weight)
        nn.init.zeros_(self.innovation.bias)
        self.direction=DirectionCorrection(k) if projection else None
        with np.load(calibration) as p:
            self.register_buffer("residual_cov",torch.tensor(p["covariance"]*p["inflation"],dtype=torch.complex64))

    def posterior(self,hidden):
        f = decode(hidden,self.final_norm,self.features)
        ctx = self.read(hidden[:,1::2]).reshape(len(f),8,8,-1)
        features = self.physical(torch.cat([f,ctx],-1))
        y = self.predict(features)
        hist_pred = torch.view_as_complex(f[...,:-4].reshape(len(f),8,8,-1,4,2).contiguous())
        past,pred = hist_pred[...,:self.k,:],hist_pred[...,self.k:,:]
        base = pred[...,0,:]
        phase = (pred.conj()*base[...,None,:]).sum(-1,keepdim=True)
        aligned = pred*phase/phase.abs().clamp_min(self.eps)
        spread = (aligned-base[...,None,:]).abs().square().sum(-1).mean(-1).sqrt()[...,None]
        mix = y[...,:len(ORDERS)].softmax(-1)
        central = (aligned*mix[...,None]).sum(-2)
        adjust = torch.view_as_complex(y[...,len(ORDERS):len(ORDERS)+8].tanh().reshape(*base.shape,2).contiguous())
        central = central + .5*(spread+.002)*adjust
        gain = torch.expm1(8*f[...,-4:-3])
        # Expected tangent error from variance across causally extrapolated rows.
        residual = aligned-central[...,None,:]
        scatter = residual.mH @ residual / len(ORDERS)
        last=past[...,-1,:]
        l,r=last[...,:-1],last[...,1:]
        inner=(l.conj()*r).sum(-1)
        coherence=inner.abs().square()/(l.abs().square().sum(-1)*r.abs().square().sum(-1)).clamp_min(1e-22)
        group=torch.bucketize(1-coherence,torch.tensor([1e-4,.01,.10,.45],device=f.device))
        group=group+5*torch.eye(8,dtype=torch.long,device=f.device)
        ramp=torch.exp(1j*inner.angle()[...,None]*torch.arange(4,device=f.device))
        if self.risk:
            order,ridge,backward=self.orders[0]
            prior=ar(past[...,:-1,:],min(order,self.k-2),ridge,backward)
            phase=(prior.conj()*last).sum(-1,keepdim=True)
            error=last-prior*phase/phase.abs().clamp_min(self.eps)
            ratio=error.abs().square().sum(-1)
            group=group*6+torch.bucketize(ratio,torch.tensor([1e-7,1e-5,.001,.01,.1],device=f.device))
            step=(last.conj()*base).sum(-1,keepdim=True)
            transported=error*step/step.abs().clamp_min(self.eps)
            # Learn an equivariant correction along recent forecast innovations.
            params=self.innovation(features).tanh()
            central=central+torch.complex(params[...,0:1],params[...,1:2])*transported
            vector=last-step.conj()/step.abs().clamp_min(self.eps)*base
            central=central+.15*torch.complex(params[...,2:3],params[...,3:4])*vector*step/step.abs().clamp_min(self.eps)
        if self.enhanced:
            group=(64*f[...,-1]).round().long()
        calib=self.residual_cov[group]*ramp.conj().unsqueeze(-1)*ramp.unsqueeze(-2)
        if self.direction is not None:
            central,calib=self.direction(past,pred,central,calib,features)
        mean = central*gain
        var = (y[...,-2:-1]-5).clamp(-15,4).exp()
        mult = y[...,-1:].clamp(-10,4).exp()
        cov = gain.square()[...,None]*(var[...,None]*scatter + mult[...,None]*calib)
        weight = f[...,-3].mean(2)*4
        return mean,cov,weight

    def forward(self,hidden,steps=8):
        mean,cov,weight=self.posterior(hidden)
        mu=mean.to(torch.complex128)
        q=mu.conj().unsqueeze(-1)*mu.unsqueeze(-2)+cov.to(torch.complex128)
        idx=torch.arange(8,device=q.device)
        direct=mu[:,idx,idx].conj()
        outgoing=q.sum(1)-q[:,idx,idx]
        reg=unit(torch.linalg.solve(outgoing+torch.eye(4,device=q.device),direct.unsqueeze(-1)).squeeze(-1))
        starts=torch.stack([unit(direct),reg],dim=1)
        starts=torch.cat([starts,protected_starts(q,mu,weight,4,self.implicit)],dim=1)
        if self.sampled is None:
            beams,val=refine(q,mu,weight,starts,steps,self.implicit)
        else:
            beams,val=self.sampled(mu,cov.to(torch.complex128),weight,starts,steps)
        beam=beams[torch.arange(len(q),device=q.device),val.argmax(1)]
        return (beam*math.sqrt(TX_POWER)).to(torch.complex64),mean,cov


class LearnedBeamformer(nn.Module):
    def __init__(self,context="lfm",risk=False,k=8,adapter="frozen",projection=False,implicit=False,enhanced=False,samples=0):
        super().__init__()
        self.backbone=SmallBackbone.load("lfm2-230m")
        self.k=k
        self.tokenizer=NumericalTokens(self.backbone.hidden,feature_count(k))
        self.head=HiddenSolver(self.backbone.hidden,self.backbone.model.embedding_norm.weight,risk,k,projection,implicit,enhanced,samples)
        self.forecast=RefinedForecast(k) if enhanced else None
        if adapter=="lora":
            self.backbone.attach_lora(ModelConfig(lora_layers=self.backbone.lora_layers))
        self.context=context

    def encode(self,h,w,n):
        f=numeric_features(h,w,n,self.forecast)
        tokens=self.tokenizer(f)
        if self.context=="identity":
            return F.normalize(tokens,dim=-1)*math.sqrt(tokens.shape[-1])*self.head.final_norm
        if self.context=="suffix":
            # All 64 readout queries can attend to every chronological link observation.
            numeric,queries=tokens[:,::2],tokens[:,1::2]
            hidden=self.backbone(torch.cat([numeric,queries],dim=1))
            return torch.stack((hidden[:,:64],hidden[:,64:]),dim=2).flatten(1,2)
        hidden=self.backbone(tokens)
        return hidden

    def forward(self,h,w,n,steps=8):
        return self.head(self.encode(h,w,n),steps)
