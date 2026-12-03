"""Full synchronous complex history -> numeric tokens -> LFM2 hidden states -> beams."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from d2d_beamforming.simulation import TX_POWER
from d2d_inkling.schema import ModelConfig
from d2d_inkling.small_backbone import SmallBackbone
from d2d_inkling.solver import SolverHead


MAX_HISTORY = 24
N_FEATURES = 26


@dataclass(frozen=True)
class HistoryConfig:
    k: int
    adapter: str = "frozen"
    auxiliary: float = 0.0

    def __post_init__(self):
        if self.k not in (1, 4, 8, 16, 24):
            raise ValueError("Unknown registered history length")
        if self.adapter not in ("frozen", "lora") or self.auxiliary < 0:
            raise ValueError("Invalid adapter mode or Gram loss weight")


def gram_features(unit):
    """16 independent real entries of the Hermitian row-channel matrix h^H h."""
    gram = unit.conj().unsqueeze(-1) * unit.unsqueeze(-2)
    row, col = torch.triu_indices(4, 4, 1, device=unit.device)
    return torch.cat((gram.diagonal(dim1=-2, dim2=-1).real, gram[..., row, col].real,
                      gram[..., row, col].imag), -1)


def snapshot_features(h, noise):
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    unit = h / norm.clamp_min(1e-30)
    snr = norm.square() * (TX_POWER / noise.reshape(-1, 1, 1, 1, 1))
    return torch.cat((unit.real, unit.imag, torch.log1p(snr) / 12, gram_features(unit),
                      torch.ones_like(norm)), -1)


class HistoryTokenizer(nn.Module):
    """One jointly encoded ordered window per link. Width and parameters are fixed across K."""
    def __init__(self, hidden, width=128):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(MAX_HISTORY * N_FEATURES, width), nn.GELU(),
                                     nn.Linear(width, width))
        self.latest = nn.Linear(N_FEATURES, width)
        self.links = nn.Sequential(nn.Linear(width + 3, width), nn.GELU(), nn.Linear(width, hidden))
        self.rx = nn.Linear(width + 1, hidden)
        self.tx = nn.Linear(width + 1, hidden)
        self.register_buffer("diagonal", torch.eye(8), persistent=False)

    def forward(self, h, weights, noise):
        x = snapshot_features(h, noise).permute(0, 2, 3, 1, 4)
        ordered = F.pad(x, (0, 0, MAX_HISTORY - x.shape[-2], 0))
        links = self.history(ordered.flatten(-2)) + self.latest(x[..., -1, :])
        b = h.shape[0]
        ids = self.diagonal.expand(b, 8, 8).unsqueeze(-1)
        wr = weights[:, :, None, None].expand(-1, -1, 8, -1)
        wt = weights[:, None, :, None].expand(-1, 8, -1, -1)
        link_tokens = self.links(torch.cat((links, ids, wr, wt), -1)).flatten(1, 2)
        rx_tokens = self.rx(torch.cat((links.mean(2), weights.unsqueeze(-1)), -1))
        tx_tokens = self.tx(torch.cat((links.mean(1), weights.unsqueeze(-1)), -1))
        return torch.cat((link_tokens, rx_tokens, tx_tokens), 1)


class HistoryBeamformer(nn.Module):
    def __init__(self, config: HistoryConfig, backbone=None):
        super().__init__()
        self.config = config
        self.backbone = SmallBackbone.load("lfm2-230m") if backbone is None else backbone
        self.tokenizer = HistoryTokenizer(self.backbone.hidden)
        self.head = SolverHead(ModelConfig(hidden=self.backbone.hidden, readout_dim=256))
        if config.adapter == "lora":
            self.backbone.attach_lora(ModelConfig(lora_layers=self.backbone.lora_layers))

    def forward(self, h, weights, noise, *, return_gram=False):
        if h.ndim != 5 or tuple(h.shape[1:]) != (self.config.k, 8, 8, 4) or not h.is_complex():
            raise ValueError("Expected complete complex H[f-K:f] in [batch,time,rx,tx,port] order")
        # Canonicalize actual labeled pairs before using the causal decoder's row-major layout.
        # Registered receiver weights rank pairs, with direct-link gain breaking weight ties.
        slots = torch.arange(8, device=h.device)
        strength = h[:, -1, slots, slots].abs().square().sum(-1)
        order = strength.argsort(descending=True, stable=True)
        order = order.gather(1, weights.gather(1, order).argsort(descending=True, stable=True))
        batch = torch.arange(h.shape[0], device=h.device)[:, None, None]
        canonical = h.permute(0, 2, 3, 1, 4)[batch, order[:, :, None], order[:, None, :]]
        embeds = self.tokenizer(canonical.permute(0, 3, 1, 2, 4), weights.gather(1, order), noise)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=h.is_cuda):
            hidden = self.backbone(embeds)
        w, _ = self.head(hidden)
        inverse = order.argsort()
        w = w.gather(1, inverse.unsqueeze(-1).expand(-1, -1, 4))
        if not return_gram:
            return w
        # The same q, rho, pi used by the solver define its unit-trace spatial matrix.
        link = self.head.link_head(self.head.trunk(hidden[:, :64].float())).reshape(-1, 8, 8, 14)
        link = link[batch, inverse[:, :, None], inverse[:, None, :]]
        q = torch.complex(link[..., 1:5], link[..., 5:9])
        q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
        rho = link[..., 9].sigmoid()[..., None, None]
        gram = rho * q.unsqueeze(-1) * q.conj().unsqueeze(-2)
        gram = gram + (1 - rho) * torch.diag_embed(link[..., 10:14].softmax(-1))
        return w, gram


def gram_error(gram, target):
    """Mean cross-link squared Frobenius error on nonzero next-frame unit-trace Grams."""
    power = target.abs().square().sum(-1)
    ref = target.conj().unsqueeze(-1) * target.unsqueeze(-2) / power[..., None, None].clamp_min(1e-30)
    mask = (power > 0) & ~torch.eye(8, dtype=torch.bool, device=target.device)
    error = (gram - ref).abs().square().sum(dim=(-1, -2))
    return error.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
