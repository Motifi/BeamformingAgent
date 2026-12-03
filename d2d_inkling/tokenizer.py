"""Numeric event tokenizer for the Inkling beamforming model.

Consumes the raw event batch produced by :func:`collate_frames` (schema
contract: newest observation in slot ``t=0``, canonical role slots) and returns
float32 ``inputs_embeds`` for the backbone:

* tokens 0..63  link tokens in row-major canonical order (position = r*8 + j),
* tokens 64..71 Rx query tokens i = 0..7,
* tokens 72..79 Tx query tokens i = 0..7.

Each link runs one shared lightweight event MLP over its standardized events.
The link token concatenates the newest valid event representation with an
age-weighted pool of the whole valid history (weights ``exp(-age / tau)`` over
the RAW ``AGE`` feature, ``tau`` learnable, init 3.0, clamped to >= 0.25), adds
Rx/Tx role and direct-link markers, and unobserved links fall back to a
learnable missing-link vector. Rx/Tx query tokens share one base vector plus
role markers; Rx queries additionally encode the raw rate weights through a
small MLP. A per-token RMS calibration runs after assembling all 80 tokens so
the whole sequence enters the backbone at per-token RMS ~= |gamma| (eps 1e-6,
matching the backbone's ``rms_norm_eps``).
"""
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from .schema import (
    AGE,
    D_SHAPE,
    EVENT_FEATURE_DIM,
    HAS_PREV,
    INTERVAL,
    N_RX,
    N_TX,
    VALID,
    FrameInput,
    ModelConfig,
)

# Diff block D_SHAPE..INTERVAL (features 17..34): meaningless without an older observation.
DIFF = slice(D_SHAPE.start, INTERVAL + 1)

_STD_FLOOR = 1e-6   # features with population std below this keep std = 1
_RMS_EPS = 1e-6     # matches the backbone's rms_norm_eps
_POOL_EPS = 1e-12   # keeps the pool normalization finite without valid events
_TAU_MIN = 0.25     # lower clamp of the learnable age scale


def _to_tensor(x, dtype: torch.dtype) -> torch.Tensor:
    """numpy array or torch tensor -> detached tensor of ``dtype``."""
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype)
    return torch.from_numpy(np.ascontiguousarray(x)).to(dtype)


class EventStandardizer(nn.Module):
    """Per-feature mean/std over VALID events only; saved with checkpoints.

    Registers buffers ``mean``/``std`` (float32 [39]) and ``count`` (int64),
    plus the float64 Welford accumulators ``run_mean``/``run_m2`` so an
    incremental fit can resume from a checkpoint. Features VALID (37) and
    HAS_PREV (38) are never standardized (mean 0, std 1). ``fit(events,
    valid)`` merges the statistics of the rows where ``valid`` is true and may
    be called incrementally (batched over routes or one frame at a time);
    ``finalize()`` publishes the buffers; ``reset()`` clears everything.
    ``transform(events, valid)`` returns a standardized float32 copy where
    invalid slots are all-zero and, on valid slots, the diff block (features
    17..34) is zeroed when the event has no older usable observation -- invalid
    events and invalid diffs are masked independently. With ``count == 0`` the
    transform keeps valid slots unchanged (mean 0, std 1); constant features
    also keep std = 1 so the division is always finite.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(EVENT_FEATURE_DIM))
        self.register_buffer("std", torch.ones(EVENT_FEATURE_DIM))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))
        self.register_buffer("run_mean", torch.zeros(EVENT_FEATURE_DIM, dtype=torch.float64))
        self.register_buffer("run_m2", torch.zeros(EVENT_FEATURE_DIM, dtype=torch.float64))

    def reset(self) -> "EventStandardizer":
        """Clear accumulated and published statistics."""
        with torch.no_grad():
            self.run_mean.zero_()
            self.run_m2.zero_()
            self.count.zero_()
            self.mean.zero_()
            self.std.fill_(1.0)
        return self

    @torch.no_grad()
    def fit(self, events, valid) -> "EventStandardizer":
        """Merge float64 Welford statistics of the rows where ``valid`` is true."""
        x = _to_tensor(events, torch.float64).reshape(-1, EVENT_FEATURE_DIM)
        x = x[_to_tensor(valid, torch.bool).reshape(-1)]
        # Accumulators live on the module's device (CUDA when the tokenizer is
        # trained on GPU, CPU for stub runs); move the selected rows there.
        x = x.to(self.run_mean.device)
        n = int(x.shape[0])
        if n == 0:
            return self
        old_n, batch_n = float(self.count), float(n)
        batch_mean = x.mean(0)
        delta = batch_mean - self.run_mean
        batch_m2 = (x - batch_mean).square().sum(0)
        self.run_mean.add_(delta * (batch_n / (old_n + batch_n)))
        self.run_m2.add_(batch_m2 + delta.square() * (old_n * batch_n / (old_n + batch_n)))
        self.count.add_(n)
        return self

    @torch.no_grad()
    def finalize(self) -> "EventStandardizer":
        """Publish float32 mean/std buffers; constant features keep std = 1."""
        if int(self.count) > 0:
            self.mean.copy_(self.run_mean.to(torch.float32))
            std = (self.run_m2 / float(self.count)).sqrt()
            self.std.copy_(torch.where(std > _STD_FLOOR, std, torch.ones_like(std)).to(torch.float32))
        self.mean[VALID].zero_()
        self.std[VALID].fill_(1.0)
        self.mean[HAS_PREV].zero_()
        self.std[HAS_PREV].fill_(1.0)
        return self

    @torch.no_grad()
    def transform(self, events, valid, has_prev=None) -> torch.Tensor:
        """Standardized float32 copy of ``events``; invalid slots are all-zero.

        Valid slots keep the VALID/HAS_PREV bits untouched (mean 0, std 1) and
        their diff block (features 17..34) is zeroed when the event has no
        older usable observation. ``has_prev`` defaults to the raw HAS_PREV
        feature of ``events``.
        """
        x = _to_tensor(events, torch.float32)
        v = _to_tensor(valid, torch.bool)
        hp = _to_tensor(has_prev if has_prev is not None else x[..., HAS_PREV], torch.bool)
        out = ((x - self.mean) / self.std) * v.unsqueeze(-1).to(x.dtype)
        out[..., DIFF] = out[..., DIFF] * hp.unsqueeze(-1).to(x.dtype)
        return out


def collate_frames(frames: Sequence[FrameInput]) -> dict[str, torch.Tensor]:
    """Stack FrameInput objects into a CPU torch batch dict (fresh memory)."""
    return {
        "events": torch.from_numpy(np.stack([f.events for f in frames])),
        "valid": torch.from_numpy(np.stack([f.valid for f in frames])),
        "has_prev": torch.from_numpy(np.stack([f.has_prev for f in frames])),
        "observed": torch.from_numpy(np.stack([f.observed for f in frames])),
        "weights": torch.from_numpy(np.stack([f.weights for f in frames])),
    }


class EventTokenizer(nn.Module):
    """Numeric event tokenizer producing float32 ``inputs_embeds`` [B, 80, hidden].

    One shared event MLP (39 -> event_dim -> GELU -> event_dim) runs over every
    standardized event of every link at once. Per link, the concatenation
    ``[newest, pooled]`` goes through Linear(2*event_dim -> link_dim) -> GELU ->
    Linear(link_dim -> hidden); ``newest`` is the representation of the newest
    VALID event (slot t = 0 in well-formed data, otherwise the first valid
    slot) and ``pooled`` is the age-weighted mean of all valid events with
    weights ``exp(-age / tau)`` over the RAW AGE feature, normalized per link
    (zeros when the link has no valid event). Unobserved links
    (``observed[r, j] == False``) use the learnable ``missing_link`` vector
    instead of the MLP output; role embeddings are still added. Query tokens
    share ``shared_query_base`` plus ``role_type_embed`` markers; Rx queries add
    ``weight_encoding(weights[i])``, computed from the RAW weight scalar (no
    log transform; non-finite weights are mapped to 0 by a nan_to_num guard so
    the encoding stays deterministic and finite). The final calibration
    ``x * gamma / sqrt(mean(x^2) + 1e-6)`` with learnable per-dim ``gamma``
    (init ones) runs on the assembled 80-token sequence, queries included, so
    every token enters the backbone at per-token RMS ~= |gamma|.

    ``forward`` is fully vectorized (no Python loops over batch, links or K),
    runs in float32, and is differentiable w.r.t. every parameter; the
    standardizer transform uses buffers only, so no gradient flows through the
    statistics. Extra batch keys (e.g. swap groups) are ignored.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.standardizer = EventStandardizer()
        self.event_mlp = nn.Sequential(
            nn.Linear(EVENT_FEATURE_DIM, config.event_dim), nn.GELU(),
            nn.Linear(config.event_dim, config.event_dim),
        )
        self.link_mlp = nn.Sequential(
            nn.Linear(2 * config.event_dim, config.link_dim), nn.GELU(),
            nn.Linear(config.link_dim, config.hidden),
        )
        self.tau = nn.Parameter(torch.tensor(3.0))
        self.missing_link = nn.Parameter(torch.randn(config.hidden) * 0.02)
        self.rx_role_embed = nn.Embedding(N_RX, config.hidden)
        self.tx_role_embed = nn.Embedding(N_TX, config.hidden)
        self.direct_cross_embed = nn.Embedding(2, config.hidden)
        self.role_type_embed = nn.Embedding(2, config.hidden)
        if config.role_init_scale is not None:
            if not np.isfinite(config.role_init_scale) or config.role_init_scale < 0:
                raise ValueError("role_init_scale must be finite and nonnegative")
            # Rx/Tx queries reuse the same Rx/Tx tables. The query-only
            # role_type table keeps its original initialization.
            with torch.no_grad():
                for table in (self.rx_role_embed, self.tx_role_embed, self.direct_cross_embed):
                    table.weight.mul_(config.role_init_scale)
        self.shared_query_base = nn.Parameter(torch.randn(config.hidden) * 0.02)
        self.weight_encoding = nn.Sequential(
            nn.Linear(1, config.query_dim), nn.GELU(),
            nn.Linear(config.query_dim, config.hidden),
        )
        self.gamma = nn.Parameter(torch.ones(config.hidden))

    def forward(self, batch: dict) -> torch.Tensor:
        events = batch["events"].float()
        valid = batch["valid"].bool()
        has_prev = batch["has_prev"].bool()
        observed = batch["observed"].bool()
        rate_weights = torch.nan_to_num(batch["weights"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        hidden = self.config.hidden
        device = events.device
        batch_size, n_rx, n_tx = events.shape[0], events.shape[1], events.shape[2]

        # Shared event MLP over all events of all links at once (invalid rows are zero).
        reps = self.event_mlp(self.standardizer.transform(events, valid, has_prev))

        # Newest valid event per link: smallest t with valid == True.
        first = (valid.to(torch.int32).cumsum(-1) == 1) & valid
        newest = (reps * first.unsqueeze(-1)).sum(-2)

        # Age-weighted pool over the valid history: exp(-age / tau) on RAW AGE,
        # shifted by the link's newest valid slot to stay overflow/underflow-free.
        neg_age = -events[..., AGE] / self.tau.clamp(min=_TAU_MIN)
        logits = neg_age.masked_fill(~valid, -torch.inf)
        top = logits.max(-1, keepdim=True).values
        top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
        pool_w = torch.exp(logits - top)
        pool_w = pool_w / pool_w.sum(-1, keepdim=True).clamp_min(_POOL_EPS)
        pooled = (reps * pool_w.unsqueeze(-1)).sum(-2)

        content = self.link_mlp(torch.cat([newest, pooled], dim=-1))
        content = torch.where(observed.unsqueeze(-1), content, self.missing_link)

        rx = self.rx_role_embed(torch.arange(n_rx, device=device))
        tx = self.tx_role_embed(torch.arange(n_tx, device=device))
        direct = self.direct_cross_embed((torch.arange(n_rx, device=device)[:, None]
                                          == torch.arange(n_tx, device=device)[None, :]).long())
        links = content + rx[:, None] + tx[None, :] + direct
        links = links.reshape(batch_size, n_rx * n_tx, hidden)

        markers = self.role_type_embed(torch.arange(2, device=device))
        rx_query = (self.shared_query_base + markers[0] + rx
                    + self.weight_encoding(rate_weights.unsqueeze(-1)))
        tx_query = self.shared_query_base + markers[1] + tx
        tokens = torch.cat(
            [links, rx_query, tx_query.unsqueeze(0).expand(batch_size, -1, -1)], dim=1)

        # Per-token RMS calibration on the assembled 80-token sequence.
        rms = tokens.square().mean(-1, keepdim=True)
        return tokens * self.gamma / torch.sqrt(rms + _RMS_EPS)
