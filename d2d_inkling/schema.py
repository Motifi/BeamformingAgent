"""Shared constants, tensor contracts and configuration for the Inkling beamforming model.

Numeric conventions (identical to ``d2d_beamforming``):
  * Raw channels ``h`` and delivered pilots ``pilot_obs`` have axes ``[frame, rx, tx, port]``
    and each entry is a complex row channel over four Tx ports.
  * A beam for transmit frame ``f`` is decided at decision frame ``d = f - 1``.
  * ``W[tx, port]`` is complex with units sqrt(watt); every Tx row has total power 1e-4 W.
  * Received power at Rx ``r`` for Tx ``j`` is ``|h[r, j, f] @ W[j, f]|**2`` with no conjugation
    of ``h`` inside the product (``h`` is a row vector, ``W`` a column vector).

Policy input whitelist (nothing else may reach the model):
  delivered numeric CSI pilots, the sampling clock (frame indices/periods/delays),
  pilot reliability (per-link pilot variance) and per-Rx rate weights.
  ``h`` is read only for training labels and scoring. Map/route ids are used for
  splitting, logging and aggregation only. The fixed system power (1e-4 W) and the
  receiver noise power are constants used for unit scaling, not learned inputs.
"""
from dataclasses import dataclass

import numpy as np

from d2d_beamforming.simulation import FRAME_SECONDS, ROOT, TX_POWER, panel

N_RX = 8
N_TX = 8
N_PORT = 4
N_LINK = N_RX * N_TX
N_QUERY = 8
N_TOKEN = N_LINK + 2 * N_QUERY  # 64 link tokens, 8 Rx queries, 8 Tx queries
HIDDEN = 2304
K_EVENTS = 4

INKLING_DIR = ROOT / ".research/pretrained/inkling-2-mini-nf4"
INKLING_REVISION = "22035f8bf3fd71a588d78591f8b3ec45c0994524"
SMALL_BACKBONES = {
    "delphi-273m": {
        "repo": "marin-community/delphi-3e20-273Mparams-223Btokens",
        "revision": "ed94c48deb1d5db5a5cfe55e95abb9fccbdfcbe0",
        "model_type": "qwen3",
        "config_blob": "905b3fc0a65dd9ba7bfce04278408db9bdaa428f",
        "weights_sha256": "2bc96cd7936d72defd560743a3d24b9d87ffcfca41d1ec5dffa896ae4c528f5c",
    },
    "lfm2-230m": {
        "repo": "LiquidAI/LFM2.5-230M-Base",
        "revision": "9d2be5519834990d30996f878b6771cccbd24f2c",
        "model_type": "lfm2",
        "config_blob": "7889b3e0cc33c91ded72d818112705b075b73ae8",
        "weights_sha256": "e91eb22c0aeae0bcbea8ade56f5cfe3cf91bca0c34e859adacae8f4445416fe6",
    },
}

# ---------------------------------------------------------------------------
# Event feature layout, one row per usable pilot observation of one link.
# ---------------------------------------------------------------------------
SHAPE_DIM = 16
# Indices inside EVENT_FEATURE_DIM:
SHAPE = slice(0, 16)          # normalized Gram Q/(trace+eps): 4 real diag, then (re, im)
                              # for (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
STRENGTH = 16                 # log(trace(Q)+eps), unit-scaled pilot
D_SHAPE = slice(17, 33)       # shape minus the previous valid observation's shape
D_STRENGTH = 33               # strength minus previous valid observation's strength
INTERVAL = 34                 # sample-frame gap to the previous valid observation
AGE = 35                      # planned send frame (d+1) minus this sample frame
LOG_VAR = 36                  # log(pilot_variance[rx, tx]) of the link
VALID = 37                    # 1 when the slot holds a real delivered observation
HAS_PREV = 38                 # 1 when an older usable observation exists for the link
EVENT_FEATURE_DIM = 39

EPS = 1e-30


@dataclass(frozen=True)
class FrameInput:
    """Everything the policy may see for one decision frame, in canonical order.

    ``order[i]`` is the original index occupying canonical slot ``i``; the same
    permutation is applied to the Rx and Tx axes. All matrices below are indexed
    by canonical slots, so ``events[r, j]`` is the link between original Rx
    ``order[r]`` and original Tx ``order[j]``. ``swap_groups`` lists canonical
    slots whose complete allowed inputs are identical; the integrated model
    assigns one representative beam to every member of a group before the
    inverse permutation.
    """

    events: np.ndarray      # float32 [8, 8, K, 39], raw (unstandardized) features
    valid: np.ndarray       # bool [8, 8, K], slot holds a delivered observation
    has_prev: np.ndarray    # bool [8, 8, K], older usable observation exists
    observed: np.ndarray    # bool [8, 8], link has at least one usable observation
    weights: np.ndarray     # float32 [8] rate weights in canonical order
    order: np.ndarray       # int64 [8], canonical slot -> original index
    swap_groups: tuple = ()  # tuple of tuples of canonical slots (fully swappable)

    def __post_init__(self):
        assert self.events.shape == (N_RX, N_TX, self.events.shape[2], EVENT_FEATURE_DIM)
        assert self.events.shape[2] >= 1, "at least one event slot is required"
        assert self.events.dtype == np.float32
        assert self.valid.shape == self.events.shape[:3]
        assert self.has_prev.shape == self.events.shape[:3]
        assert self.observed.shape == (N_RX, N_TX)
        assert self.weights.shape == (N_RX,)
        assert self.order.shape == (N_RX,)


@dataclass(frozen=True)
class FrameLabel:
    """Ground truth for one decision frame, in original index order."""

    h: np.ndarray           # complex64 [8, 8, 4] true send-frame channel h[f]
    noise_w: float          # receiver noise power in watts (system constant)
    weights: np.ndarray     # float32 [8] rate weights in original order


def canonical_channel(label: FrameLabel, order: np.ndarray) -> np.ndarray:
    """Relabel a true channel into canonical slot order (rows and columns)."""
    return label.h[order][:, order]


def inverse_permute_beam(beam_canonical: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Map a canonical-order W [8, 4] back to original Tx indexing."""
    out = np.empty_like(beam_canonical)
    out[order] = beam_canonical
    return out


@dataclass
class ModelConfig:
    """Hyperparameters of the tokenizer, backbone usage and solver head."""

    k_events: int = K_EVENTS
    event_dim: int = 256            # event MLP width
    link_dim: int = 512             # pre-projection width of the link representation
    query_dim: int = 256            # shared query MLP width
    hidden: int = HIDDEN
    readout_dim: int = 512          # shared readout trunk width
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_layers: tuple = (20, 21, 22, 23)   # last four independent (non-loop) decoder layers
    scale_max: float = 2.0           # s in (0, 2)
    lambda_min: float = 0.1         # lambda in (0.1, 2)
    lambda_max: float = 2.0
    price_scale: float = 8.0        # a = price_scale * softmax(alpha over the 8 Rx)
    price_mode: str = "learned"     # "learned" | "fixed" (a_r == 1) | "identity" (a_r == 0, A = lambda I)
    solver_dtype: str = "complex64"
    role_init_scale: float | None = None  # multiplier for the three role tables used by link tokens

    def to_dict(self):
        return dict(k_events=self.k_events, event_dim=self.event_dim, link_dim=self.link_dim,
                    query_dim=self.query_dim, hidden=self.hidden, readout_dim=self.readout_dim,
                    lora_rank=self.lora_rank, lora_alpha=self.lora_alpha,
                    lora_layers=list(self.lora_layers), scale_max=self.scale_max,
                    lambda_min=self.lambda_min, lambda_max=self.lambda_max,
                    price_scale=self.price_scale, price_mode=self.price_mode,
                    solver_dtype=self.solver_dtype, role_init_scale=self.role_init_scale)


@dataclass
class TrainConfig:
    """Training and evaluation protocol knobs."""

    seed: int = 0
    maps_train: int = len({m for m, _, _ in panel("train").entries})
    dev_maps: tuple = tuple(sorted({m for m, _, _ in panel("dev").entries}))
    first_decision: int = panel("train").first_frame - 1
    last_decision: int = panel("train").last_frame - 1
    holdout_first_frame: int = panel("holdout").first_frame
    holdout_last_frame: int = panel("holdout").last_frame
    task_lr: float = 3e-4
    lora_lr: float = 1e-4
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    batch_frames: int = 2
    grad_accum: int = 1
    stage1_steps: int = 1500
    stage2_steps: int = 500
    warmup_steps: int = 50
    log_every: int = 25
    eval_steps: int = 250
    quick_check_steps: int = 60

    def to_dict(self):
        return dict(seed=self.seed, maps_train=self.maps_train, dev_maps=list(self.dev_maps),
                    first_decision=self.first_decision, last_decision=self.last_decision,
                    holdout_first_frame=self.holdout_first_frame,
                    holdout_last_frame=self.holdout_last_frame, task_lr=self.task_lr,
                    lora_lr=self.lora_lr, optimizer=self.optimizer, weight_decay=self.weight_decay,
                    grad_clip=self.grad_clip, batch_frames=self.batch_frames,
                    grad_accum=self.grad_accum, stage1_steps=self.stage1_steps,
                    stage2_steps=self.stage2_steps, warmup_steps=self.warmup_steps,
                    log_every=self.log_every, eval_steps=self.eval_steps,
                    quick_check_steps=self.quick_check_steps)


TRAIN_ROUTES_KEY = "train"
DEV_ROUTES_KEY = "dev"


def route_frame_lists(splits, section):
    """Yield (map, route, path) triples from protocol/splits.json for a section."""
    for entry in splits[section]:
        yield int(entry["map"]), int(entry["route"]), entry["path"]
