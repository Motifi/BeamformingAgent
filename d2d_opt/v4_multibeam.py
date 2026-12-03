"""Conditional mixture density for complex projective beam displacements at interference nulls."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def norm(z):
    return (z.abs().square().sum(-1,keepdim=True)).clamp_min(1e-20).sqrt()


def phase(z):
    return torch.where(z.abs()>1e-12,z/z.abs().clamp_min(1e-12),torch.ones_like(z))


def components(z):
    return torch.view_as_real(z.contiguous()).flatten(-2)


def complex_view(z):
    return torch.view_as_complex(z.unflatten(-1,(-1,2)).contiguous())


def tangent(w,z):
    return z-(w.conj()*z).sum(-1,keepdim=True)*w


def multiply(a,z):
    return (a@z.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def physical_features(hist,point,innov,anchor,weight,context):
    """All inputs are observed hidden readouts or their causal deterministic functions."""
    h=hist.transpose(1,2).transpose(2,3)
    a=anchor/norm(anchor)
    beamphase=phase(a.gather(-1,a.abs().argmax(-1,keepdim=True)))
    a=a*beamphase.conj()
    ptype=point.dtype
    eye=torch.eye(8,device=a.device,dtype=torch.bool)
    gauge=phase(point.gather(-1,point.abs().argmax(-1,keepdim=True))).conj()
    mu=point*gauge
    row_norm=norm(mu)
    scale=norm(innov).square().mean(1).clamp_min(1e-9).sqrt()
    align=phase((h.conj()*mu.unsqueeze(-2)).sum(-1,keepdim=True))
    hs=h*align
    residual=(hs-mu.unsqueeze(-2))/(scale+.008*row_norm+.001).unsqueeze(-2)
    residual=residual/(1+norm(residual)/5)
    samples=mu[:,None]+innov*gauge[:,None]
    field=torch.einsum("bsrtp,btp->bsrt",samples,a)
    q=field.abs().square();sig=q.diagonal(dim1=-2,dim2=-1)
    interference=1+q.masked_fill(eye,0.).sum(-1)
    price=weight[:,None]*sig/(interference*(sig+interference))
    # Local quadratic sensitivity of the rates to each transmitter's spatial direction.
    cov=torch.einsum("bsr,bsrtp,bsrtq->btpq",price.to(ptype),samples.conj(),samples)/samples.shape[1]
    identity=torch.eye(4,device=a.device,dtype=ptype)
    pr=identity-a.unsqueeze(-1)*a.conj().unsqueeze(-2)
    metric=identity+pr@cov@pr
    eig,vec=torch.linalg.eigh((metric+metric.mH).to(torch.complex128)*.5)
    eig=eig.clamp_min(1)
    root=((vec*eig.sqrt().unsqueeze(-2))@vec.mH).to(ptype)
    inverse=((vec*eig.rsqrt().unsqueeze(-2))@vec.mH).to(ptype)
    q0=q.mean(1);den=interference.mean(1)
    desired=sig.mean(1);mean_price=price.mean(1)
    projection=(mu*a[:,None]).sum(-1,keepdim=True)
    sens=torch.log1p(mean_price[...,None]*row_norm.squeeze(-1).square()).clamp_max(20)
    diag=eye.expand(len(a),-1,-1)
    bcast=lambda q:q[...,None].expand_as(sens)
    scalars=torch.stack([torch.log1p(row_norm.squeeze(-1))/5,torch.log1p(scale.squeeze(-1))/3,
        (scale/(row_norm+1e-5)).squeeze(-1).clamp_max(3),torch.log1p(q0)/6,
        sens/8,bcast(torch.log1p(den))/5,bcast(torch.log1p(desired))/6,bcast(weight),diag.float()],-1)
    local=torch.cat([components(residual.flatten(-2)),components(mu/(row_norm+1e-5)),components(projection/(1+q0.sqrt()).unsqueeze(-1)),
        scalars,context.float()],-1)
    return local,a,beamphase,root,inverse,sens


def encode_target(anchor,beamphase,root,teacher):
    """Affine chart on CP^3. Axis phase is fixed independently for each transmitter."""
    u=teacher*beamphase.conj()
    u=u*phase((u.conj()*anchor).sum(-1,keepdim=True))
    transverse=tangent(anchor,u)
    theta=torch.atan2(norm(transverse),(anchor.conj()*u).sum(-1,keepdim=True).real.clamp_min(0))
    v=multiply(root,transverse*theta/norm(transverse))
    # Soft compression preserves tiny null corrections and keeps rare large rotations bounded.
    return components(v*torch.asinh(norm(v)) /norm(v))


def decode(anchor,beamphase,inverse,code):
    z=complex_view(code)
    z=z*torch.sinh(norm(z).clamp_max(12.))/norm(z)
    v=tangent(anchor[:,None],multiply(inverse[:,None],z))
    angle=norm(v).clamp_max(math.pi/2)
    u=anchor[:,None]*angle.cos()+v*angle.sin()/norm(v)
    return u/norm(u)*beamphase[:,None]


class Mixture(nn.Module):
    """Per-Tx mixture components have a learned full-rank conditional covariance."""
    def __init__(self,inputs,modes=5,rank=2,width=80):
        super().__init__()
        self.modes=modes;self.rank=rank
        self.link=nn.Sequential(nn.Linear(inputs,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.receiver=nn.Linear(width,width)
        self.attention=nn.Linear(width,3)
        self.tx=nn.Sequential(nn.Linear(width*4+8,width*2),nn.LayerNorm(width*2),nn.SiLU(),nn.Linear(width*2,width),nn.SiLU())
        self.out=nn.Linear(width,modes*(1+8+8+8*rank))
        nn.init.normal_(self.out.weight,std=.008);nn.init.zeros_(self.out.bias)

    def forward(self,features,anchor,sens):
        link=self.link(features)
        link=link+self.receiver(link.mean(2))[:,:,None]
        logits=self.attention(link)
        prior=torch.stack([torch.zeros_like(sens),.6*sens,sens*.25],-1)
        weight=(logits+prior).softmax(1)
        pooled=torch.einsum("brth,brtk->bthk",link,weight).flatten(-2)
        i=torch.arange(8,device=link.device)
        state=self.tx(torch.cat([pooled,link[:,i,i],components(anchor)],-1))
        raw=self.out(state).unflatten(-1,(self.modes,17+8*self.rank))
        logits=raw[...,0]
        mean=raw[...,1:9]
        std=.015+F.softplus(raw[...,9:17]-1.3).clamp_max(2.5)
        factor=raw[...,17:].unflatten(-1,(8,self.rank)).clamp(-2.5,2.5)
        return logits,mean,std,factor,state


def nll(output,target):
    logits,mean,std,factor,_=output
    delta=(target.unsqueeze(-2)-mean).unsqueeze(-1)
    # Woodbury solution of diagonal plus low-rank covariance.
    v=factor/std.unsqueeze(-1)
    diff=delta/std.unsqueeze(-1)
    m=torch.eye(v.shape[-1],device=v.device)+v.transpose(-1,-2)@v
    chol=torch.linalg.cholesky(m)
    z=v.transpose(-1,-2)@diff
    q=diff.square().sum((-1,-2))-(z*torch.cholesky_solve(z,chol)).sum((-1,-2))
    logdet=2*std.log().sum(-1)+2*chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    return -torch.logsumexp(logits.log_softmax(-1)-.5*(q+logdet),-1).mean()/8


def noise_design(count,seed,rank=2):
    # Equal fixed QMC points for every policy. The first 8 uniforms select per-Tx mixture labels.
    u=torch.quasirandom.SobolEngine(8*(1+8+rank),scramble=True,seed=seed).draw(count).to("cuda")
    u=u.reshape(count,8,1+8+rank).clamp(1e-5,1-1e-5)
    return u[...,0],math.sqrt(2)*torch.erfinv(2*u[...,1:]-1)


def proposals(outputs,anchor,beamphase,inverse,design,mode):
    logits,mu,std,factor,_=outputs
    choice,normal=design
    b,t,k,d=mu.shape;count=len(choice)
    selection=(logits.softmax(-1).cumsum(-1)[:,None]<choice[None,...,None]).sum(-1).clamp_max(k-1)
    row=torch.arange(b,device=mu.device)[:,None,None];tx=torch.arange(t,device=mu.device)[None,None]
    central=(logits.softmax(-1).unsqueeze(-1)*mu).sum(-2)
    m=mu[row,tx,selection];s=std[row,tx,selection];f=factor[row,tx,selection]
    z=s*normal[None,...,:d]+(f@normal[None,...,d:,None]).squeeze(-1)
    if mode=="single":
        scales=torch.linspace(-.35,1.8,count,device=mu.device)[None,:,None,None]
        code=central[:,None]*scales
    elif mode=="random":
        # Preserve each learned sample's length while randomizing its spatial direction.
        radius=(m+z-central[:,None]).norm(dim=-1,keepdim=True)
        orientation=F.normalize(normal[None,...,:d].roll(2,-1),dim=-1)
        code=central[:,None]+radius*orientation
    else:
        code=m+z
    code=torch.cat([central[:,None],code],1)
    w=decode(anchor,beamphase,inverse,code)
    return torch.cat([(anchor*beamphase)[:,None],w],1)
