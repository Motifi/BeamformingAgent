"""Predict field changes on an anchor and generate joint projected WSR updates."""
import torch
from torch import nn
from .v3_beam import BeamGenerator,compress,norm,packed,phase,rates


class FieldGenerator(BeamGenerator):
    def __init__(self,heads=9):
        super().__init__(heads)
        del self.link_drive,self.port_drive
        self.field=nn.Sequential(nn.Linear(64+80,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,28))
        self.schedule=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,heads*2))
        for a in (self.field[-1],self.schedule[-1]):
            nn.init.zeros_(a.weight); nn.init.zeros_(a.bias)
        self.steps=nn.Parameter(torch.full((heads,),-.5))

    def forward(self,ctx,rows,mu,cov,wt,anchor,supervision=False):
        v,wp,mu,rows,root,_,feat,d,_=self.geometry(rows,mu,cov,wt,anchor)
        local=self.link(torch.cat([self.context(ctx.float()),feat],-1))
        centered=rows-mu.unsqueeze(-2)
        row_scale=norm(mu).clamp_min(1e-5)
        # Causal spread, measured on the six forward predictions instead of distant history.
        spread=(centered[...,4:,:].abs().square().sum(-1).mean(-1,keepdim=True)+(.001*row_scale).square()).sqrt()
        normalized=centered/spread[...,None,:]
        field_input=torch.cat([local,packed(compress(normalized).flatten(-2))],-1)
        coef=self.field(field_input).tanh()
        coef=torch.view_as_complex(coef.reshape(*coef.shape[:-1],14,2).contiguous())
        delta=(coef[...,:10,None]*compress(normalized)).sum(-2)+coef[...,10:]
        delta=delta*spread
        delta=delta*(.3*row_scale/norm(delta).clamp_min(1e-10)).clamp_max(1.)
        # The target phase gauge is defined by the causal mean. Changes along it cannot alter WSR.
        corrected=mu+delta
        b=len(v);h=self.heads
        vexp=v[:,None]
        alt=corrected[:,None].expand(-1,h,-1,-1,-1)
        idx=torch.arange(8,device=v.device)
        eye=torch.eye(8,device=v.device,dtype=torch.bool)
        channel_unc=torch.einsum("bti,brtij,btj->brt",v.conj(),cov,v).real.clamp_min(0)
        sched=self.schedule(local.mean(2)).reshape(b,8,h,2).transpose(1,2)
        priors=torch.zeros(h,8,device=v.device)
        for j in range(1,h): priors[j,(j-1)%8]=-1.6 if j<=8 else 1.
        rxwt=wt[:,None]*(priors[None]+sched[...,0].tanh()).exp()
        def gradient(ch,sw):
            field=torch.einsum("bhrtj,btj->bhrt",ch,v)
            p=field.abs().square()
            s=p.diagonal(dim1=-2,dim2=-1)
            den=1+(p+channel_unc[:,None]).masked_fill(eye,0).sum(-1)
            price=sw*s/(den*(s+den))
            direct=(sw*field.diagonal(dim1=-2,dim2=-1)/den)[...,None]*ch[:,:,idx,idx].conj()
            out=torch.einsum("bhr,bhrt,bhrti->bhti",price.to(ch.dtype),field,ch.conj())
            covw=torch.einsum("brtij,btj->brti",cov,v)
            out=out+torch.einsum("bhr,brti->bhti",price.to(ch.dtype),covw)
            return direct-out
        grad=gradient(alt,rxwt)-gradient(mu[:,None],wt[:,None])
        step=(.1+2.5*(self.steps[None,:,None]+sched[...,1]).sigmoid())[...,None]
        direction=torch.einsum("btij,bhtj->bhti",root@root,grad)
        direction=direction*(.85/norm(direction).clamp_min(.85))*step
        new=vexp+direction
        proposals=torch.cat([vexp,new/norm(new).clamp_min(1e-12)],1)
        with torch.no_grad():
            r=rates(corrected.detach(),proposals)
            rr=torch.stack([rates(rows[...,j,:],proposals) for j in (0,2,3,4,6,8,9)],-1)
            pred=r-r[:,:1]
            inp=torch.cat([pred[...,None],rr-rr[:,:1],(rr.std(-1)-rr.std(-1)[:,:1])[...,None]],-1)
        pooled=local.mean(2).detach()[:,None].expand(-1,inp.shape[1],-1,-1)
        residual=self.rank(torch.cat([pooled,inp],-1)).squeeze(-1)
        score=pred+residual-residual[:,:1]
        if supervision:
            return proposals*wp[:,None],score,(corrected,mu,spread,v)
        return proposals*wp[:,None],score


def auxiliary(state,truth):
    corrected,mu,spread,v=state
    actual=truth*phase((truth.conj()*mu).sum(-1,keepdim=True))
    err=(corrected-actual)/spread.clamp_min(1e-8)
    uncorrected=(mu-actual)/spread.clamp_min(1e-8)
    robust=(1+err.abs().square().sum(-1)).sqrt()
    value=(robust-(1+uncorrected.abs().square().sum(-1)).sqrt()).mean()
    return value
