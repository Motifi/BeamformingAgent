"""Differentiable per-Rx rates and weighted sum rate for physical beams.

Matches the physical reference scorer ``d2d_beamforming.metrics.score_physical``
numerically on identical inputs: receive power is ``|h[r, j] @ W[j]|**2`` with no
conjugation of the complex row channel ``h``, and every Tx row of ``W`` carries
total power ``TX_POWER``. The computation is noise-normalized with
``v = W / sqrt(TX_POWER)`` and ``g = h * sqrt(TX_POWER / noise_w)``, so
``rate_r = log2(1 + |g[r, r] @ v[r]|^2 / (1 + sum_{j != r} |g[r, j] @ v[j]|^2))``
equals the scorer's watts-domain formula exactly in real arithmetic. ``h`` may be
in canonical or original slot order as long as it matches ``W``.
"""
import math

import torch

from .schema import N_PORT, N_RX, N_TX, TX_POWER

LN2 = math.log(2.0)


def wsr_terms(
    h: torch.Tensor, W: torch.Tensor, weights: torch.Tensor, noise_w: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable per-Rx rates and WSR.

    h complex [B, 8, 8, 4] (Rx, Tx, port), W complex [B, 8, 4], weights float
    [B, 8] or [8], noise_w the shared scalar or one noise power per frame [B] in watts. Returns
    (rates [B, 8], wsr [B]) in the dtype promoted from h and W.
    """
    if h.ndim != 4 or tuple(h.shape[1:]) != (N_RX, N_TX, N_PORT):
        raise ValueError(f"expected h [B, {N_RX}, {N_TX}, {N_PORT}] complex, got {tuple(h.shape)}")
    if W.ndim != 3 or tuple(W.shape[1:]) != (N_TX, N_PORT):
        raise ValueError(f"expected W [B, {N_TX}, {N_PORT}] complex, got {tuple(W.shape)}")
    if h.shape[0] != W.shape[0]:
        raise ValueError("h and W must share the batch dimension")
    if not (torch.is_complex(h) and torch.is_complex(W)):
        raise ValueError("h and W must be complex")
    noise = torch.as_tensor(noise_w, dtype=torch.float64, device=h.device)
    if noise.shape not in ((), (h.shape[0],)) or not torch.all(torch.isfinite(noise) & (noise > 0)):
        raise ValueError("noise_w must be a finite positive scalar or a [B] vector")
    weights = torch.as_tensor(weights)
    if tuple(weights.shape) not in ((N_RX,), (h.shape[0], N_RX)):
        raise ValueError(f"expected weights [8] or [B, 8], got {tuple(weights.shape)}")

    v = W / math.sqrt(TX_POWER)
    scale = (TX_POWER / noise).sqrt().to(h.real.dtype).reshape(-1, 1, 1, 1)
    g = h * scale
    links = torch.einsum("brjp,bjp->brj", g, v)  # no conjugation of the row channel
    power = links.real.square() + links.imag.square()
    diagonal = torch.eye(N_RX, dtype=torch.bool, device=power.device)
    signal = power[:, torch.arange(N_RX, device=power.device), torch.arange(N_RX, device=power.device)]
    interference = 1.0 + power.masked_fill(diagonal, 0.0).sum(-1)
    rates = torch.log1p(signal / interference) / LN2
    wsr = (rates * weights).sum(-1)
    return rates, wsr


def wsr_loss(
    h: torch.Tensor, W: torch.Tensor, weights: torch.Tensor, noise_w: float | torch.Tensor
) -> torch.Tensor:
    """Negative mean WSR (scalar, differentiable)."""
    _, wsr = wsr_terms(h, W, weights, noise_w)
    return -wsr.mean()
