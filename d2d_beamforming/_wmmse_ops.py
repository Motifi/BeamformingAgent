"""Numerical operations for the fixed-power conditional WMMSE solver."""
import torch


def unit_beams(beams: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.vector_norm(beams, dim=-1, keepdim=True)
    fallback = torch.zeros_like(beams)
    fallback[..., 0] = 1
    return torch.where(norms > 0, beams / norms.clamp_min(torch.finfo(norms.dtype).tiny), fallback)


def leakage_beams(
    channels: torch.Tensor,
    weights: torch.Tensor | None = None,
    regularization: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """Solve a weighted leakage system per transmitter and enforce unit power."""
    links, ports = channels.shape[-2:]
    diagonal = torch.eye(links, device=channels.device, dtype=torch.bool)
    direct = channels.diagonal(dim1=1, dim2=2).transpose(1, 2).conj()
    outgoing = channels.transpose(1, 2).masked_fill(diagonal[..., None], 0).to(torch.complex128)
    weighted = outgoing if weights is None else weights.transpose(1, 2)[..., None] * outgoing
    covariance = outgoing.mH @ weighted
    identity = torch.eye(ports, dtype=outgoing.dtype, device=channels.device)
    regularization = torch.as_tensor(regularization, device=channels.device, dtype=covariance.real.dtype)
    system = covariance + regularization[..., None, None] * identity
    solution = torch.linalg.solve(system, direct.to(outgoing.dtype).unsqueeze(-1))
    return unit_beams(solution.squeeze(-1).to(channels.dtype))


def conventional_beams(channels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Construct MRT and interference-aware regularized linear baselines."""
    direct = channels.diagonal(dim1=1, dim2=2).transpose(1, 2).conj()
    return {"mrt": unit_beams(direct), "regularized": leakage_beams(channels)}


def sphere_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Minimize wᴴAw − 2 Re(wᴴb) subject to ||w||² = 1."""
    eigenvalues, basis = torch.linalg.eigh(matrix)
    offsets = eigenvalues - eigenvalues[..., :1]
    projected = (basis.mH @ rhs.unsqueeze(-1)).squeeze(-1)
    power = projected.abs().square()
    # The shifted multiplier is nonnegative. Its unshifted value can be negative.
    lower = torch.zeros_like(offsets[..., :1])
    upper = power.sum(-1, keepdim=True).sqrt()
    tiny = torch.finfo(power.dtype).tiny
    for _ in range(36):
        shift = (lower + upper) / 2
        trial_power = (power / (offsets + shift).square().clamp_min(tiny)).sum(-1, keepdim=True)
        lower = torch.where(trial_power > 1, shift, lower)
        upper = torch.where(trial_power > 1, upper, shift)

    # If b is orthogonal to the lowest eigenspace and the limiting solution
    # lies inside the sphere, place the unused norm in that eigenspace.
    lowest = offsets <= 1e-12 * eigenvalues.abs().amax(-1, keepdim=True).clamp_min(1)
    boundary = projected.masked_fill(lowest, 0) / offsets.masked_fill(lowest, 1)
    remaining = 1 - boundary.abs().square().sum(-1, keepdim=True)
    hard_case = (remaining >= 0) & (
        projected.masked_fill(~lowest, 0).abs().amax(-1, keepdim=True)
        <= 1e-14 * power.sum(-1, keepdim=True).sqrt()
    )
    boundary[..., :1] = remaining.clamp_min(0).sqrt()
    solution = projected / (offsets + upper).clamp_min(tiny)
    coords = torch.where(hard_case, boundary, solution)
    return unit_beams((basis @ coords.unsqueeze(-1)).squeeze(-1))


def covariance_root(cov):
    """Factor a row-channel error covariance, including numerically rank-deficient edges."""
    root, info = torch.linalg.cholesky_ex(cov)
    failed = info != 0
    if not bool(failed.any()):
        return root
    matrix = cov[failed].to(torch.complex128)
    matrix = (matrix + matrix.mH) * .5
    eigenvalues, vectors = torch.linalg.eigh(matrix)
    tolerance = 32 * torch.finfo(cov.real.dtype).eps * eigenvalues.abs().amax(-1)
    if not bool(torch.isfinite(eigenvalues).all()) or bool((eigenvalues[:,0] < -tolerance).any()):
        raise ValueError('Channel error covariance has a negative eigenvalue beyond rounding precision')
    spectral = (vectors * eigenvalues.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.mH
    if cov.requires_grad and torch.is_grad_enabled():
        root = torch.empty_like(cov)
        if bool((~failed).any()):
            root[~failed] = torch.linalg.cholesky(cov[~failed])
    else:
        root = root.clone()
    root[failed] = spectral.to(cov.dtype)
    return root


def posterior(mean, cov, draws, seed):
    """Complex unit-normal draws with the conjugate-row covariance convention."""
    g = torch.Generator(device=mean.device).manual_seed(seed)
    eps = torch.randn((len(mean),draws,*mean.shape[1:],1),dtype=mean.dtype,device=mean.device,generator=g)
    root = covariance_root(cov)
    return mean[:,None] + (root[:,None] @ eps).squeeze(-1).conj()


class SampleMatrices:
    def __init__(self, h):
        self.b,self.s,self.k,_,self.p=h.shape
        self.rows,self.cols=torch.triu_indices(self.p,self.p,device=h.device)
        pair=h[...,self.rows].conj()*h[...,self.cols]
        self.outer=torch.view_as_real(pair.contiguous()).reshape(self.b,self.s*self.k,-1)
        self.by_tx=h.permute(0,3,1,2,4).contiguous().view(self.b*self.k,self.s*self.k,self.p)
        idx=torch.arange(self.k,device=h.device)
        self.direct=h[:,:,idx,idx].conj().transpose(1,2).contiguous().view(self.b*self.k,self.s,self.p)

    def receive(self,w):
        d=w.shape[1]
        columns=w.permute(0,2,3,1).reshape(self.b*self.k,self.p,d)
        return (self.by_tx@columns).view(self.b,self.k,self.s,self.k,d).permute(0,4,2,3,1)

    def update(self,price,drive):
        d=price.shape[1]
        packed=(price.reshape(self.b,d,-1)@self.outer).view(self.b,d,self.k,len(self.rows),2)/self.s
        value=torch.view_as_complex(packed.contiguous())
        spatial=value.new_zeros((self.b,d,self.k,self.p,self.p))
        spatial[...,self.rows,self.cols]=value
        spatial[...,self.cols,self.rows]=value.conj()
        by_tx=drive.permute(0,3,1,2).reshape(self.b*self.k,d,self.s)
        rhs=(by_tx@self.direct).view(self.b,self.k,d,self.p).transpose(1,2)/self.s
        return spatial,rhs
