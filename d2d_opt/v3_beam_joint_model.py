"""A learned local WSR step conditioned on a strong beam and joint empirical innovations."""
import torch
from torch import nn
from .v3_beam import packed,compress,norm,rates
from .v3_beam_field import FieldGenerator


class PosteriorStep(FieldGenerator):
    def __init__(self):
        super().__init__(9)
        self.scale=nn.Linear(64,1)
        nn.init.zeros_(self.scale.weight);nn.init.zeros_(self.scale.bias)

    def forward(self,ctx,rows,point,cov,wt,anchor,innov):
        v,wp,mu,rows,root,_,feat,_,_=self.geometry(rows,point,cov,wt,anchor)
        local=self.link(torch.cat([self.context(ctx.float()),feat],-1))
        centered=rows-mu.unsqueeze(-2)
        row_scale=norm(mu).clamp_min(1e-5)
        spread=(centered[...,4:,:].abs().square().sum(-1).mean(-1,keepdim=True)+(.001*row_scale).square()).sqrt()
        normalized=centered/spread[...,None,:]
        coef=self.field(torch.cat([local,packed(compress(normalized).flatten(-2))],-1)).tanh()
        coef=torch.view_as_complex(coef.reshape(*coef.shape[:-1],14,2).contiguous())
        delta=((coef[...,:10,None]*compress(normalized)).sum(-2)+coef[...,10:])*spread
        delta=delta*(.25*row_scale/norm(delta).clamp_min(1e-10)).clamp_max(1.)
        corrected=mu+delta
        # Rotate empirical errors with the mean so projected powers stay gauge invariant.
        gauge=point.gather(-1,point.abs().argmax(-1,keepdim=True));gauge=gauge/gauge.abs().clamp_min(1e-12)
        sigma=self.scale(local).clamp(-1.5,1.5).exp()
        sampled=corrected[:,None]+innov*gauge[:,None].conj()*sigma[:,None]
        s=sampled.shape[1];j=torch.arange(8,device=v.device)
        eye=torch.eye(8,dtype=torch.bool,device=v.device)
        field=torch.einsum("bsrtp,btp->bsrt",sampled,v)
        power=field.abs().square()
        sig=power.diagonal(dim1=-2,dim2=-1)
        den=1+power.masked_fill(eye,0).sum(-1)
        sched=self.schedule(local.mean(2)).reshape(len(v),8,9,2).transpose(1,2)
        priors=torch.cat([torch.zeros(1,8,device=v.device),-1.2*torch.eye(8,device=v.device)])
        wt_heads=wt[:,None]*(priors[None]+sched[...,0].tanh()).exp()
        price=wt_heads[:,:,None]*sig[:,None]/(den[:,None]*(sig+den)[:,None])
        direct=wt_heads[:,:,None]*field[:,None,:,j,j]/den[:,None]
        grad=torch.einsum("bhst,bstp->bhtp",direct,sampled[:,:,j,j].conj())
        grad-=torch.einsum("bhsr,bsrt,bsrtp->bhtp",price.to(v.dtype),field,sampled.conj())
        direction=torch.einsum("btij,bhtj->bhti",root@root,grad/s)
        step=(.01+.95*(self.steps[None,:,None]+sched[...,1]).sigmoid())[...,None]
        direction=direction*(.6/norm(direction).clamp_min(.6))*step
        vnew=v[:,None]+direction
        proposals=torch.cat([v[:,None],vnew/norm(vnew).clamp_min(1e-10)],1)
        projection=torch.einsum("bsrtp,bhtp->bhsrt",sampled,proposals.detach())
        px=projection.abs().square();sr=px.diagonal(dim1=-2,dim2=-1)
        conditional=torch.log2(1+sr/(1+px.masked_fill(eye,0).sum(-1)))
        er=conditional.mean(2)
        with torch.no_grad():
            rr=torch.stack([rates(rows[...,k,:],proposals) for k in (0,2,3,4,6,8,9)],-1)
            feature=torch.cat([(er-er[:,:1])[...,None],rr-rr[:,:1],(conditional.std(2)-conditional.std(2)[:,:1])[...,None]],-1)
        state=local.mean(2)[:,None].expand(-1,len(priors)+1,-1,-1)
        residual=self.rank(torch.cat([state.detach(),feature],-1)).squeeze(-1)
        pred=er.detach()-er[:,:1].detach()+residual-residual[:,:1]
        return proposals*wp[:,None],pred,(corrected,mu,spread,v),px.mean(2)
