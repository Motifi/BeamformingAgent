"""Generate multiple new unit-power joint beams in the anchor's spatial tangent plane."""
import math
import torch
from torch import nn


def norm(z):
    return torch.linalg.vector_norm(z,dim=-1,keepdim=True)


def phase(z):
    return z / z.abs().clamp_min(1e-12)


def gauge(z):
    pivot=z.gather(-1,z.abs().argmax(-1,keepdim=True))
    return phase(pivot)


def packed(z):
    return torch.view_as_real(z.contiguous()).flatten(-2)


def compress(z):
    return z/(1+z.abs())


def rates(truth,beams):
    # [B,H,T,P], no conjugation for an Rx row acting on a beam.
    proj=torch.einsum("brtp,bhtp->bhrt",truth,beams)
    p=proj.abs().square()
    direct=p.diagonal(dim1=-2,dim2=-1)
    eye=torch.eye(8,device=p.device,dtype=torch.bool)
    noise=1+p.masked_fill(eye,0).sum(-1)
    return torch.log2(1+direct/noise)


class BeamGenerator(nn.Module):
    def __init__(self,heads=5):
        super().__init__()
        self.heads=heads
        self.context=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,32),nn.SiLU())
        self.link=nn.Sequential(nn.Linear(32+20+8+2+5,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.link_drive=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,2*heads))
        self.port_drive=nn.Sequential(nn.Linear(64+8,64),nn.SiLU(),nn.Linear(64,8*heads))
        for layer in (self.link_drive[-1],self.port_drive[-1]):
            nn.init.normal_(layer.weight,std=.003)
            nn.init.zeros_(layer.bias)
        self.rank=nn.Sequential(nn.Linear(64+9,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)

    def geometry(self,rows,mu,cov,wt,v):
        with torch.no_grad():
            unit_phase=gauge(v)
            v=v*unit_phase.conj()
            mu=mu*gauge(mu).conj()
            rows=rows*phase((rows.conj()*mu.unsqueeze(-2)).sum(-1,keepdim=True))
            recv=torch.einsum("brtp,btp->brt",mu,v)
            alt=torch.einsum("brtkp,btp->brtk",rows,v)
            var=torch.einsum("bti,brtij,btj->brt",v.conj(),cov,v).real.clamp_min(0)
            eye=torch.eye(8,device=v.device,dtype=torch.bool)
            sig=recv.abs().square().diagonal(dim1=-2,dim2=-1)
            d=1+(recv.abs().square()+var).masked_fill(eye,0).sum(-1)
            prices=wt*sig/(d*(sig+d)).clamp_min(1e-12)
            sqrt_d=d.sqrt()[:,:,None,None]
            c_mu=mu.to(torch.complex128)
            q=c_mu.conj().unsqueeze(-1)*c_mu.unsqueeze(-2)+cov.to(torch.complex128)
            q=q.masked_fill(eye[None,:,:,None,None],0)
            a=torch.einsum("br,brtij->btij",prices.to(q.dtype),q)
            id4=torch.eye(4,device=v.device,dtype=q.dtype)
            vd=v.to(q.dtype)
            tangent=id4-vd.unsqueeze(-1)*vd.conj().unsqueeze(-2)
            curv=tangent@a@tangent+id4
            eig,evec=torch.linalg.eigh(curv)
            root=(evec*eig.clamp_min(1.).rsqrt().unsqueeze(-2))@evec.mH
            root=(tangent@root@tangent).to(v.dtype)
            leverage=torch.einsum("btij,brtj->brti",root,mu.conj())*prices.clamp_min(0).sqrt()[:,:,None,None]
            direction=mu/norm(mu).clamp_min(1e-8)
            dispersed=var.clamp_min(0).sqrt()[:,:, :,None]/sqrt_d
            scalar=torch.stack((torch.log1p(d)[:,:,None].expand_as(var)/8,
                                torch.log1p(sig)[:,:,None].expand_as(var)/8,
                                torch.log1p(norm(mu)[...,0])/8,
                                torch.log1p(dispersed[...,0])/4,
                                eye.expand_as(var).float()),-1)
            features=torch.cat([packed(compress((alt-recv[...,None])/sqrt_d)),
                packed(direction),packed(compress(recv[...,None]/sqrt_d)),scalar],-1)
            return v,unit_phase,mu,rows,root,leverage,features,d,prices

    def forward(self,ctx,rows,mu,cov,weight,anchor,scale=1.):
        v,global_phase,mu,rows,root,basis,features,d,prices=self.geometry(rows,mu,cov,weight,anchor)
        local=self.link(torch.cat([self.context(ctx.float()),features],-1))
        pooled_tx=local.mean(1)
        pooled_rx=local.mean(2)
        joint=torch.cat([local,pooled_tx[:,None].expand_as(local),pooled_rx[:,:,None].expand_as(local)],-1)
        drive=self.link_drive(joint).reshape(*local.shape[:3],self.heads,2).contiguous()
        drive=torch.view_as_complex(drive.tanh())
        signal=torch.einsum("brth,brtp->bhtp",drive,basis)
        free=self.port_drive(torch.cat([pooled_tx,packed(v)],-1)).reshape(len(v),8,self.heads,4,2).contiguous()
        signal=signal+torch.view_as_complex(free.tanh()).transpose(1,2)
        delta=torch.einsum("btij,bhtj->bhti",root,signal)
        delta=delta*(.65/norm(delta).clamp_min(.65))*scale
        beams=v[:,None]+delta
        beams=beams/norm(beams).clamp_min(1e-12)
        proposals=torch.cat([v[:,None],beams],1)
        with torch.no_grad():
            r=rates(mu,proposals)
            alt_rates=torch.stack([rates(rows[...,j,:],proposals) for j in (0,2,3,4,6,8,9)],-1)
            pred=(r-r[:,:1])
            alt_diff=alt_rates-alt_rates[:,:1]
            x=torch.cat([pred[...,None],alt_diff,
                         (alt_rates.std(-1)-alt_rates.std(-1)[:,:1])[...,None]],-1)
        rr=pooled_rx.detach()[:,None].expand(-1,x.shape[1],-1,-1)
        residual=self.rank(torch.cat([rr,x],-1)).squeeze(-1)
        estimate=pred+residual-residual[:,:1]
        return proposals*global_phase[:,None],estimate
