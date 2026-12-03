"""Fixed common-random-number sample-average WMMSE with implicit derivatives."""
import math

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc
from torch import nn

from .learned_sphere import Sphere


class HermitianRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix):
        eigen, vec = torch.linalg.eigh(matrix)
        root = eigen.clamp_min(0).sqrt()
        ctx.save_for_backward(vec,root)
        return (vec*root.unsqueeze(-2))@vec.mH

    @staticmethod
    def backward(ctx, grad):
        vec,root=ctx.saved_tensors
        g=vec.mH@(.5*(grad+grad.mH))@vec
        scale=root.unsqueeze(-1)+root.unsqueeze(-2)
        floor=root.amax(-1,keepdim=True).clamp_min(1e-8).unsqueeze(-1)*1e-9
        # The Sylvester derivative is defined on the covariance's range.
        divided=torch.where(scale>floor,g/scale.clamp_min(floor),0)
        return vec@divided@vec.mH


def sampled_terms(h,w,weight):
    """Compute E[WSR] and its per-sample WMMSE prices and drives."""
    recv=torch.einsum("blrti,bsti->bslrt",h,w)
    power=recv.abs().square()
    wanted=recv.diagonal(dim1=-2,dim2=-1)
    sig=wanted.abs().square()
    cross=~torch.eye(8,dtype=torch.bool,device=w.device)
    interference=1+(power*cross).sum(-1)
    coeff=weight[:,None,None]
    score=(coeff*torch.log1p(sig/interference)).sum(-1).mean(-1)
    return score,coeff*sig/(interference*(interference+sig)),coeff*wanted/interference


class SampledRefinement(nn.Module):
    def __init__(self,count):
        super().__init__()
        if count<2 or count&(count-1):
            raise ValueError("Use a power of two for antithetic common random numbers")
        points=qmc.Sobol(d=512,scramble=True,seed=48217).random_base2(int(math.log2(count))-1)
        normal=ndtri(np.clip(points,1e-12,1-1e-12)).reshape(-1,8,8,4,2)
        z=(normal[...,0]+1j*normal[...,1])/np.sqrt(2)
        self.register_buffer("z",torch.from_numpy(np.stack((z,-z),axis=1).reshape(count,8,8,4)))

    def channels(self,mean,cov):
        root=HermitianRoot.apply(cov)
        innovation=torch.einsum("brtij,lrtj->blrti",root,self.z).conj()
        return mean[:,None]+innovation

    def forward(self,mu,cov,weight,starts,steps):
        h=self.channels(mu,cov)
        q=h.conj().unsqueeze(-1)*h.unsqueeze(-2)
        ids=torch.arange(8,device=h.device)
        direct=h[:,:,ids,ids].conj()
        batch=torch.arange(len(h),device=h.device)[:,None]
        w=starts
        ns=w.shape[1]
        idx=torch.arange(ns,device=h.device)
        val,price,drive=sampled_terms(h,w,weight)
        for _ in range(steps):
            a=torch.einsum("bslr,blrtij->bstij",price.to(h.dtype),q)/len(self.z)
            b=torch.einsum("bslr,blri->bsri",drive,direct)/len(self.z)
            proposal=Sphere.apply(a,b)
            extrapolated=3*proposal-2*w
            extrapolated=extrapolated/torch.linalg.vector_norm(extrapolated,dim=-1,keepdim=True).clamp_min(1e-20)
            candidates=torch.cat([w,proposal,extrapolated],dim=1)
            values,p,d=sampled_terms(h,candidates,weight)
            chosen=values.reshape(len(w),3,ns).argmax(1)*ns+idx
            w,val,price,drive=candidates[batch,chosen],values[batch,chosen],p[batch,chosen],d[batch,chosen]
        return w,val


def verify():
    from d2d_history.baseline_solver import draws
    from .portfolio import ConditionalObjective

    torch.manual_seed(5)
    dtype=torch.complex128
    mu=torch.randn(2,8,8,4,dtype=dtype)
    factor=torch.randn(2,8,8,4,4,dtype=dtype)
    covariance=factor.mH@factor*.02
    solver=SampledRefinement(8)
    target=draws(mu.numpy(),covariance.numpy(),8)
    h=solver.channels(mu,covariance)
    sample_error=float(np.max(abs(h.numpy()-target)))
    w=torch.randn(2,3,8,4,dtype=dtype)
    w/=torch.linalg.vector_norm(w,dim=-1,keepdim=True)
    weight=torch.ones(2,8,dtype=torch.float64)
    ref=ConditionalObjective(mu.numpy(),covariance.numpy(),weight.numpy(),8)
    value=sampled_terms(h,w,weight)[0].numpy()/np.log(2.)
    score_error=float(abs(value-ref.evaluate(w.numpy(),False)).max())
    _,actual=solver(mu,covariance,weight,w,2)
    optimum=list(ref.trajectories(w.numpy(),[2]))[0][2]
    refine_error=float(abs(actual.max(1).values.numpy()/np.log(2.)-optimum).max())
    a=covariance.detach().requires_grad_()
    grad=torch.randn_like(a)
    perturb=torch.randn_like(a)
    perturb=(perturb+perturb.mH)/2
    loss=lambda c:(HermitianRoot.apply(c).conj()*grad).sum().real
    loss(a).backward()
    eps=1e-7
    finite=(loss(a+eps*perturb)-loss(a-eps*perturb))/(2*eps)
    analytic=(a.grad.conj()*perturb).sum().real
    gradient_error=abs((analytic-finite)/analytic).item()
    if max(sample_error,score_error,refine_error)>1e-7 or gradient_error>1e-5:
        raise AssertionError((sample_error,score_error,refine_error,gradient_error))
    return dict(sample_max_abs=sample_error,wsr_max_abs=score_error,
                two_step_max_abs=refine_error,root_gradient_relative_error=gradient_error)


if __name__=="__main__":
    torch.set_num_threads(2)
    print(verify())
