"""Train-fitted residual transfer and causal multiscale forecasts used inside the tokenizer."""
import numpy as np
import torch
from torch import nn

from d2d_beamforming.simulation import ROOT

SCALES=((4,3,1e-6),(6,3,1e-5),(8,4,1e-5),(12,6,3e-5),(16,8,1e-4),(24,12,1e-4))


def table(k):
    name="k8-residual-transfer" if k==8 else f"k{k}-multiscale-2.0-1e-05-backtest-risk"
    return ROOT/"results/optimization-v2/prediction"/name/"calibration.npz"


def phase(a,b):
    return torch.exp(1j*(a.conj()*b).sum(-1,keepdim=True).angle())


def bounded_fit(x,order,ridge,ar,fb=True):
    peak=torch.linalg.vector_norm(x,dim=-1).amax(-1,keepdim=True).clamp_min(1e-18)
    return ar(x/peak.unsqueeze(-1),min(order,x.shape[-2]-1),ridge,fb)*peak


def group(x,prior):
    last=x[...,-1,:]
    left,right=last[...,:-1],last[...,1:]
    inner=(left.conj()*right).sum(-1)
    coherence=inner.abs().square()/(left.abs().square().sum(-1)*right.abs().square().sum(-1)).clamp_min(1e-30)
    parent=torch.bucketize(1-coherence,torch.tensor([.0001,.01,.10,.45],device=x.device))
    parent+=5*torch.eye(8,device=x.device,dtype=parent.dtype)
    residual=last*phase(last,prior)-prior
    ratio=residual.abs().square().sum(-1)/x.abs().square().sum(-1).amax(-1).clamp_min(1e-30)
    return 6*parent+torch.bucketize(ratio,torch.tensor([1e-7,1e-5,.001,.01,.1],device=x.device))


def multi(x,ar):
    k=x.shape[-2]
    rows,risks=[],[]
    for w,p,ridge in SCALES:
        if w>k:
            continue
        rows.append(bounded_fit(x[...,-w:,:],p,ridge,ar))
        scores=[]
        for age in (1,2):
            old=x[..., max(0,k-age-w):k-age,:]
            back=bounded_fit(old,p,ridge,ar)
            y=x[...,k-age,:]
            error=y*phase(y,back)-back
            scores.append(error.abs().square().sum(-1)/old.abs().square().sum(-1).amax(-1).clamp_min(1e-30))
        risks.append((2*scores[0]+scores[1])/3)
    stack=torch.stack(rows,dim=-2)
    weights=(-2*(torch.stack(risks,dim=-1)+1e-5).log()).softmax(-1)
    index=weights.argmax(-1,keepdim=True)[...,None].expand(*stack.shape[:-2],1,4)
    ref=stack.gather(-2,index)
    center=(stack*phase(stack,ref)*weights[...,None]).sum(-2)
    return center,rows


class RefinedForecast(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        if k==8:
            with np.load(table(k)) as z:
                self.register_buffer("coef",torch.tensor(z["coef"],dtype=torch.complex64))
                self.register_buffer("beta",torch.tensor(float(z["beta"])))

    def forward(self,x,ar):
        if self.k in (16,24):
            mu,rows=multi(x,ar)
            prior,_=multi(x[...,:-1,:],ar)
            alternate=(rows[-5:]+[mu]*5)[:5]
            return torch.stack([mu,*alternate],dim=-2),group(x,prior)
        mu=bounded_fit(x,4,1e-5,ar)
        features=[]
        for age in (1,2):
            back=bounded_fit(x[...,:-age,:],4,1e-5,ar)
            last=x[...,-age,:]
            error=(last*phase(last,back)-back)*phase(back,mu)
            features.append(error)
            if age==1:
                g=group(x,back)
        alternatives=[]
        for w,p,ridge,fb in ((8,6,1e-5,False),(8,5,1e-5,True),(6,3,1e-5,True),(4,3,1e-6,True)):
            alt=bounded_fit(x[...,-w:,:],p,ridge,ar,fb)
            alternatives.append(alt)
            features.append(alt*phase(alt,mu)-mu)
        latest=x[...,-1,:]
        angle=(latest[...,:-1].conj()*latest[...,1:]).sum(-1,keepdim=True).angle()
        ramp=torch.exp(1j*angle*torch.arange(4,device=x.device))
        design=torch.stack(features,dim=-2)*ramp.conj().unsqueeze(-2)
        design=design*(2/torch.linalg.vector_norm(design,dim=-1,keepdim=True).clamp_min(1e-20)).clamp_max(1)
        delta=(design.flatten(-2).unsqueeze(-2)@self.coef[g]).squeeze(-2)
        delta=delta*(.5/torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-20)).clamp_max(1)
        refined=mu+self.beta*delta*ramp
        return torch.stack([refined,mu,*alternatives],dim=-2),g
