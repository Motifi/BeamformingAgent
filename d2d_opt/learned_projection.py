"""Phase-equivariant corrections and supervised power on directions near inferred nulls."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from d2d_beamforming.simulation import TX_POWER


def phasor(z):
    return torch.where(z.abs()>1e-12,z/z.abs().clamp_min(1e-12),torch.ones_like(z))


class DirectionCorrection(nn.Module):
    """Condition complex row and covariance corrections on phase-aligned four-port dynamics."""
    def __init__(self,k):
        super().__init__()
        self.net=nn.Sequential(nn.Linear((k+6)*8+64+3,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,18))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,past,pred,center,calib,features):
        # The common row phase and the array's linear phase ramp do not affect this readout.
        base=pred[...,0,:]
        first=base.abs().argmax(-1,keepdim=True)
        anchor=phasor(base.gather(-1,first))
        ramp=phasor((base[...,:-1].conj()*base[...,1:]).sum(-1,keepdim=True))
        port=torch.arange(4,device=base.device)
        gauge=anchor*ramp**(port-first)
        rows=torch.cat([past,pred],dim=-2)
        aligned=rows*phasor((rows.conj()*base.unsqueeze(-2)).sum(-1,keepdim=True))
        innovations=(aligned-base.unsqueeze(-2))*gauge.conj().unsqueeze(-2)
        spread=torch.linalg.vector_norm(innovations[...,-6:,:],dim=-1).mean(-1,keepdim=True)
        motion=torch.linalg.vector_norm(innovations[...,:past.shape[-2],:],dim=-1).mean(-1,keepdim=True)
        prior=calib.diagonal(dim1=-2,dim2=-1).real.sum(-1,keepdim=True).clamp_min(1e-12).sqrt()
        denom=torch.where(torch.arange(rows.shape[-2],device=base.device)[:,None]<past.shape[-2],
                          motion.unsqueeze(-2),spread.unsqueeze(-2))
        canon=torch.view_as_real(innovations/(denom+.002)).flatten(-3).clamp(-5,5)
        group=torch.cat([features,canon,spread.log1p(),motion.log1p(),prior.log()],dim=-1)
        y=self.net(group)
        delta=torch.view_as_complex(y[...,:8].tanh().reshape(*base.shape,2).contiguous())*gauge
        center=center+delta*(spread+.35*prior+.0002)
        # A learned port-wise deformation preserves positive semidefiniteness of h^Hh.
        scales=(1.5*y[...,8:12].tanh()).exp()
        rotation=torch.exp(1j*math.pi*y[...,12:16].tanh())
        transform=scales*rotation
        calib=calib*transform.conj().unsqueeze(-1)*transform.unsqueeze(-2)
        tangent=torch.eye(4,device=base.device)-base.conj().unsqueeze(-1)*base.unsqueeze(-2)/base.abs().square().sum(-1).clamp_min(1e-12)[...,None,None]
        calib=calib+(.02*prior.square()*(y[...,16:17]-3).clamp(-12,3).exp())[...,None]*tangent
        calib=calib*(y[...,17:18].clamp(-4,4).exp())[...,None]
        return center,calib


def probe_loss(truth,mean,cov,noise):
    """Probe an inferred null space and directions with finite residual signal."""
    g=truth*torch.sqrt(TX_POWER/noise)[:,None,None,None]
    with torch.no_grad():
        h=mean.detach()
        v=h.conj()/torch.linalg.vector_norm(h,dim=-1,keepdim=True).clamp_min(1e-15)
        eye=torch.eye(4,dtype=h.dtype,device=h.device)
        port=torch.arange(4,device=h.device)
        fourier=torch.exp(2j*math.pi*port[:,None]*port[None,:]/4)/2
        dic=torch.cat([eye,fourier],dim=0)
        direction=dic-(dic*v.conj().unsqueeze(-2)).sum(-1,keepdim=True)*v.unsqueeze(-2)
        direction=direction/torch.linalg.vector_norm(direction,dim=-1,keepdim=True).clamp_min(1e-5)
        # A finite offset also supervises the signed mean error in the tangent plane.
        offsets=torch.tensor([0.,.002,.018,.09,0.,-.002,-.018,-.09],device=h.device)
        direction=direction+offsets[:,None]*v.unsqueeze(-2)
    target=(g.unsqueeze(-2)*direction).sum(-1).abs().square()
    nominal=(mean.unsqueeze(-2)*direction).sum(-1).abs().square()
    unc=torch.einsum("...ki,...ij,...kj->...k",direction.conj(),cov,direction).real.clamp_min(0)
    loss=F.smooth_l1_loss((nominal+unc).log1p(),target.log1p(),reduction="none")
    mask=~torch.eye(8,device=g.device,dtype=torch.bool)
    return loss[:,mask].mean()
