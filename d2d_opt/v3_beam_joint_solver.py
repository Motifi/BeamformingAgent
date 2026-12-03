"""Batched CPU-equivalent forty JointDirections proposals from supplied empirical samples."""
from itertools import combinations
import torch
from .delivery_solver import four_port,unit


class JointForty:
    def __init__(self):
        self.eig=four_port()
        self.ix=torch.arange(8,device="cuda")
        self.mask=torch.tensor([[i in sub for i in range(8)] for k in (2,3,4,5) for sub in combinations(range(8),k)],device="cuda")
        self.cross=~torch.eye(8,device="cuda",dtype=torch.bool)

    def terms(self,h,wt,w,full=True):
        field=torch.einsum("bsrtp,bktp->bksrt",h,w)
        p=field.abs().square()
        r=field.diagonal(dim1=-2,dim2=-1); sig=r.abs().square()
        d=1+p.masked_fill(~self.cross,0).sum(-1)
        avg=(wt[:,None,None]*torch.log2(1+sig/d)).sum(-1).mean(-1)
        if not full:return avg
        return avg,wt[:,None,None]*sig/(d*(d+sig)),wt[:,None,None]*r/d

    def starts(self,h,wt,top):
        mu=h.mean(1)
        q=torch.einsum("bsrti,bsrtj->brtij",h.conj(),h)/h.shape[1]
        cross=q*self.cross[None,:,:,None,None]
        a=torch.einsum("br,mr,brtij->bmtij",wt.to(h.dtype),self.mask.to(h.dtype),cross)
        eig,vec=self.eig.eig(a)
        direct=mu[:,self.ix,self.ix].conj()
        coord=vec.mH @ direct[:,None,:,:,None]
        match=unit((vec@(coord/(1+eig.clamp_min(0)[...,None]))).squeeze(-1))
        null=torch.where(self.mask[None,:,:,None],match,vec[...,0])
        pool=torch.cat((match,null),1)
        values=torch.cat([self.terms(h,wt,b,False) for b in pool.split(48,1)],1)
        keep=torch.argsort(values,dim=1,descending=True,stable=True)[:,:top]
        selected=pool[torch.arange(len(pool),device=h.device)[:,None],keep]
        leak=mu*self.cross[None,:,:,None]
        glm=torch.einsum("brti,brtj->btij",leak.conj(),leak)
        reg=unit(torch.linalg.solve(glm+torch.eye(4,device=h.device),direct[...,None]).squeeze(-1))
        return torch.cat([selected,unit(direct)[:,None],reg[:,None]],1)

    def propose(self,h,wt,steps,top):
        w=self.starts(h,wt,top)
        b,s,r,t,p=h.shape;k=w.shape[1]
        gram=(h.conj().unsqueeze(-1)*h.unsqueeze(-2)).reshape(b,s*r,-1)/s
        matched=h[:,:,self.ix,self.ix].conj()
        value,price,drive=self.terms(h,wt,w)
        j=torch.arange(k,device=h.device)
        for _ in range(steps):
            a=(price.flatten(2).to(h.dtype)@gram).reshape(b,k,t,p,p)
            rhs=torch.einsum("bkst,bstp->bktp",drive,matched)/s
            added=self.eig.sphere(a,rhs)
            candidates=torch.cat((w,added,unit(3*added-2*w)),1)
            val,pr,dr=self.terms(h,wt,candidates)
            idx=val.reshape(b,3,k).argmax(1)*k+j
            bi=torch.arange(b,device=h.device)[:,None]
            w,value,price,drive=candidates[bi,idx],val[bi,idx],pr[bi,idx],dr[bi,idx]
        return w

    @torch.no_grad()
    def __call__(self,point,err,wt):
        h=point[:,None]+err[:,::2]
        base=self.propose(h,wt,20,8)
        centers=point[:,None]+.8*err[:,0:12:2]
        local=centers[:,:,None]+.35*err[:,None,12:28:4]
        shifted=self.propose(local.flatten(0,1),wt[:,None].expand(-1,6,-1).reshape(-1,8),10,3)
        allw=torch.cat([base,shifted.reshape(len(h),30,8,4)],1)
        score=self.terms(point[:,None]+err[:,1::2],wt,allw,False)
        win=score.argmax(-1)
        selected=allw[torch.arange(len(allw),device=h.device),win]
        return selected,allw,score
