"""Sphere-constrained complex quadratic update and its implicit tangent derivative."""
import torch


class Sphere(torch.autograd.Function):
    @staticmethod
    def forward(ctx,mat,b):
        eigen,vec=torch.linalg.eigh(mat)
        delta=(eigen-eigen[...,:1]).clamp_min(0)
        rhs=(vec.mH@b.unsqueeze(-1)).squeeze(-1)
        energy=rhs.abs().square()
        hi=torch.linalg.vector_norm(b,dim=-1,keepdim=True)
        lo=torch.zeros_like(hi)
        for _ in range(34):
            mid=(hi+lo)*.5
            above=(energy/(delta+mid).clamp_min(1e-120).square()).sum(-1,keepdim=True)>1
            lo,hi=torch.where(above,mid,lo),torch.where(above,hi,mid)
        lowest=delta<=1e-12*eigen.abs().amax(-1,keepdim=True).clamp_min(1)
        boundary=rhs/torch.where(lowest,1.,delta)
        boundary=boundary.masked_fill(lowest,0)
        missing=1-boundary.abs().square().sum(-1,keepdim=True)
        hard=(missing>=0)&(rhs.masked_fill(~lowest,0).abs().amax(-1,keepdim=True)<=1e-14*torch.linalg.vector_norm(b,dim=-1,keepdim=True))
        boundary[...,:1]=missing.clamp_min(0).sqrt()
        off=delta+hi
        coords=torch.where(hard,boundary,rhs/off.clamp_min(1e-120))
        x=(vec@coords.unsqueeze(-1)).squeeze(-1)
        x=x/torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1e-100)
        # In degenerate eigenspaces the minimizer is nonunique. Use the continuous
        # range-space component for the derivative and leave its arbitrary phase fixed.
        floor=eigen.abs().amax(-1,keepdim=True).clamp_min(1)*1e-10
        inv=(vec/off.clamp_min(floor).unsqueeze(-2))@vec.mH
        ctx.save_for_backward(x,inv)
        return x

    @staticmethod
    def backward(ctx,grad):
        x,inv=ctx.saved_tensors
        yg=(inv@grad.unsqueeze(-1)).squeeze(-1)
        yx=(inv@x.unsqueeze(-1)).squeeze(-1)
        ratio=(x.conj()*yg).sum(-1,keepdim=True).real/(x.conj()*yx).sum(-1,keepdim=True).real.clamp_min(1e-100)
        db=yg-ratio*yx
        da=-db.unsqueeze(-1)*x.conj().unsqueeze(-2)
        return .5*(da+da.mH),db


def verify():
    """Check the intended real derivative over complex Hermitian problem data."""
    from d2d_history.baseline_solver import sphere

    torch.manual_seed(0)
    rnd=lambda *shape:torch.randn(*shape,dtype=torch.complex128)
    s=rnd(16,4,4)
    a=(s.mH@s).requires_grad_()
    b=rnd(16,4).requires_grad_()
    x=Sphere.apply(a,b)
    expected=torch.from_numpy(sphere(a.detach().numpy(),b.detach().numpy()))
    forward=(x-expected).abs().max().item()
    u=rnd(16,4,4)
    da=(u+u.mH)*.5
    db,c=rnd(16,4),rnd(16,4)
    loss=lambda z:(z.conj()*c).sum().real
    loss(x).backward()
    exact=(a.grad.conj()*da).sum().real+(b.grad.conj()*db).sum().real
    eps=1e-4
    finite=(loss(Sphere.apply(a+eps*da,b+eps*db))-loss(Sphere.apply(a-eps*da,b-eps*db)))/(2*eps)
    error=((exact-finite).abs()/exact.abs()).item()
    # A force along the highest eigendirection leaves a nonempty minimizing null space.
    hard_a=torch.diag(torch.tensor([0.,1.,2.,3.],dtype=torch.complex128))[None]
    hard_b=torch.tensor([[0,0,0,1]],dtype=torch.complex128)
    hard_x=Sphere.apply(hard_a,hard_b)
    hard_ref=torch.from_numpy(sphere(hard_a.numpy(),hard_b.numpy()))
    hard_error=(hard_x-hard_ref).abs().max().item()
    if forward>1e-7 or hard_error>1e-7 or error>1e-5:
        raise AssertionError((forward,hard_error,error))
    return dict(random_forward_max_abs=forward,hard_case_max_abs=hard_error,
                finite_difference_epsilon=eps,derivative_relative_error=error)


if __name__=="__main__":
    print(verify())
