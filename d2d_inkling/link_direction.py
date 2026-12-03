"""Controlled "predict the next-frame interference direction" attribution experiment.

Single-variable question: with the SAME historical CSI and the SAME fixed-power
solver as ``results/inkling/diagnostics/analyze_pilot_spatial_information.py``
(22.0730 bit/s/Hz on the dev panel), does replacing only the 56 interference-link
spatial shapes with Inkling-predicted 4x4 PSD unit-trace matrices beat the
history-Gram shapes?

Pipeline
--------
* input: strictly the four newest delivered pilot observations of every link
  (decision frame d = f - 1, ``strict_window=True`` so no fifth observation
  leaks into the canonical ordering or the features);
* ``history_gram`` reproduces the physical teacher's ``Q_hist`` exactly;
* tokenizer -> frozen Inkling 2 Mini NF4 backbone -> read head over ONLY the
  last layer's 64 link hidden states -> one 4x4 Hermitian PSD unit-trace matrix
  per link (complex lower-triangular factor ``L`` with positive diagonal,
  ``S = L L^H / tr(L L^H)``, rank up to four);
* controlled solver: keep the 8 direct ``Q_hist[j, j]`` and every trace, replace
  only ``Q_new[r, j] = tr(Q_hist[r, j]) * S_pred[r, j]`` for r != j, then reuse
  the archived diagnostic's 256-candidate selection, 20 fixed-power joint
  updates, power normalisation and ``score_physical`` scorer.

Training runs two stages over deterministic stratified (route, decision)
windows: history-Gram reconstruction warm-up for all 64 links, then next-frame
interference-direction prediction with a loss combining the 4x4 shape error and
the leakage error on unit candidate beams. Zero-energy truth links are masked.

Commands
--------
    python -m d2d_inkling.link_direction sanity
    python -m d2d_inkling.link_direction train --out results/inkling/direction-attribution-s0
    python -m d2d_inkling.link_direction eval --checkpoint <ckpt> --out <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import strict_history as sh
from .data import RouteTrajectory
from .model import backbone_device
from .schema import (DEV_ROUTES_KEY, HIDDEN, INKLING_REVISION, K_EVENTS, N_PORT, N_RX,
                     N_TX, TRAIN_ROUTES_KEY, TX_POWER, ModelConfig, route_frame_lists)
from .tokenizer import EventTokenizer, collate_frames

ROOT = Path(__file__).resolve().parent.parent
DEV_FRAMES = tuple(range(25, 64))
DEV_DECISIONS = tuple(f - 1 for f in DEV_FRAMES)
N_LINK = N_RX * N_TX
CROSS_MASK = sh.CROSS
DIRECT_MASK = ~sh.CROSS
# Diagonals and strict lower triangle of the 4x4 factor L (diagonal is real positive).
_DIAG = ((0, 0), (1, 1), (2, 2), (3, 3))
_OFF = ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2))
BASELINE_HISTORY_WSR = 22.07300405205644


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class DirectionConfig:
    """Experiment configuration."""

    seed: int = 0
    k_events: int = K_EVENTS
    # deterministic stratified window schedule
    decisions: tuple = (24, 31, 38, 45, 52, 59, 62)
    rounds: int = 4
    warmup_windows: int = 256
    prediction_windows: int = 1024
    checkpoint_windows: tuple = (128, 256, 512, 1024)
    # optimisation
    effective_batch: int = 8
    micro_batch: int = 2
    tokenizer_lr: float = 1e-3
    head_lr: float = 2e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    # read head
    head_width: int = 256
    head_depth: int = 2
    # loss weights
    recon_shape_weight: float = 1.0
    recon_gain_weight: float = 1.0
    direction_shape_weight: float = 1.0
    leakage_weight: float = 5.0
    # evaluation
    dev_micro_batch: int = 4

    def to_dict(self):
        out = dataclasses.asdict(self)
        out["decisions"] = list(self.decisions)
        out["checkpoint_windows"] = list(self.checkpoint_windows)
        return out

    @classmethod
    def from_dict(cls, data):
        values = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        values["decisions"] = tuple(values["decisions"])
        values["checkpoint_windows"] = tuple(values["checkpoint_windows"])
        return cls(**values)


# ---------------------------------------------------------------------------
# Deterministic stratified window schedule
# ---------------------------------------------------------------------------
def _split_entries(section):
    splits = json.loads((ROOT / "protocol/splits.json").read_bytes())
    entries = []
    for map_id, route, path in route_frame_lists(splits, section):
        entries.append(dict(map=int(map_id), route=int(route), path=path))
    return entries


def train_entries():
    return _split_entries(TRAIN_ROUTES_KEY)


def dev_entries():
    return _split_entries(DEV_ROUTES_KEY)


def build_schedule(config: DirectionConfig):
    """(route index, decision) windows stratified by route, covering several times.

    Round ``r`` visits every training route in a fresh pseudo-random order and
    assigns ``decisions[(r + visit) % len(decisions)]``; the warm-up phase takes
    the first ``warmup_windows`` windows and direction prediction the following
    ``prediction_windows``, so each route contributes several decision frames.
    """
    rng = np.random.default_rng(config.seed)
    windows = []
    for round_index in range(config.rounds):
        order = rng.permutation(320)
        for visit, route in enumerate(order):
            decision = config.decisions[(round_index + visit) % len(config.decisions)]
            windows.append((int(route), int(decision)))
    needed = config.warmup_windows + config.prediction_windows
    if len(windows) < needed:
        raise ValueError(f"schedule has {len(windows)} windows, need {needed}")
    return windows[:needed]


# ---------------------------------------------------------------------------
# Window data: strict four-observation input plus physical-teacher targets
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class WindowData:
    route_index: int
    decision: int
    map_id: int
    noise_w: float
    frame: object                  # FrameInput, canonical order, strict four observations
    order: np.ndarray              # canonical slot -> original index [8]
    weights: np.ndarray            # canonical rate weights [8]
    weights_original: np.ndarray   # rate weights in ORIGINAL Rx order [8]
    q_hist: np.ndarray             # [8, 8, 4, 4] complex128 in ORIGINAL order
    shape_hist: np.ndarray         # [8, 8, 4, 4] complex64 canonical
    log_gain: np.ndarray           # [8, 8] float32 canonical
    hist_positive: np.ndarray      # [8, 8] bool
    shape_true: np.ndarray         # [8, 8, 4, 4] complex64 canonical
    true_positive: np.ndarray      # [8, 8] bool
    candidates: np.ndarray         # [8, 8, C, 4] complex64 canonical
    truth: np.ndarray | None = None  # [8, 8, 4] complex128 send-frame channel (dev only)


def prepare_windows(entries, windows, k_events: int, include_truth: bool = False,
                    corrupt_truth: bool = False, verbose: bool = False):
    """Build WindowData for a list of (route index, decision) windows."""
    out = []
    started = time.perf_counter()
    for count, (route_index, decision) in enumerate(windows):
        entry = entries[route_index]
        with RouteTrajectory(ROOT / entry["path"]) as traj:
            frame = traj.frame_input(decision, k_events, strict_window=True)
            order = np.asarray(frame.order, dtype=np.int64)
            weights = np.asarray(frame.weights, dtype=np.float32)
            weights_original = np.empty(N_RX, np.float32)
            weights_original[order] = weights
            q_hist = sh.history_gram(traj, [decision])[0]
            shape_hist, log_gain, hist_positive = sh.gram_shape(q_hist)
            shape_hist = sh.original_to_canonical(shape_hist, order)
            log_gain = log_gain[order][:, order]
            hist_positive = hist_positive[order][:, order]
            label = traj.frame_label(decision + 1)
            noise_w = float(traj.noise_w)
            if corrupt_truth:
                rng = np.random.default_rng(9_000 + count)
                fake = (rng.normal(size=label.h.shape)
                        + 1j * rng.normal(size=label.h.shape)).astype(np.complex64)
                shape_true, true_positive = sh.target_shape(fake, order)
            else:
                shape_true, true_positive = sh.target_shape(label.h, order)
            teacher = sh.solve_candidates(q_hist[None], weights_original)[1][0]   # [8, 4] original Tx
            candidates = sh.leakage_candidates(shape_hist[None], teacher[order][None],
                                               np.array([decision * 1000 + route_index]))[0]
            out.append(WindowData(
                route_index=route_index, decision=decision, map_id=entry["map"],
                noise_w=noise_w, frame=frame, order=order, weights=weights,
                weights_original=weights_original,
                q_hist=q_hist, shape_hist=shape_hist.astype(np.complex64),
                log_gain=log_gain.astype(np.float32), hist_positive=hist_positive,
                shape_true=shape_true.astype(np.complex64), true_positive=true_positive,
                candidates=candidates,
                truth=(np.array(label.h) if include_truth else None)))
        if verbose and (count + 1) % 128 == 0:
            print(f"  prepared {count + 1}/{len(windows)} windows "
                  f"({time.perf_counter() - started:.1f}s)", flush=True)
    return out


def dev_windows_for(entries):
    windows = []
    for route_index in range(len(entries)):
        for decision in DEV_DECISIONS:
            windows.append((route_index, decision))
    return windows


def gain_statistics(windows):
    """Mean/std of the log trace over positive-trace links of the training windows."""
    values = np.concatenate([w.log_gain[w.hist_positive].astype(np.float64) for w in windows])
    return float(values.mean()), float(values.std() + 1e-12)


# ---------------------------------------------------------------------------
# Read head
# ---------------------------------------------------------------------------
class DirectionHead(nn.Module):
    """Last-layer link hidden states -> 4x4 PSD unit-trace shape + log gain.

    ``S = L L^H / tr(L L^H)`` with complex lower-triangular ``L`` and a
    softplus-positive real diagonal: Hermitian PSD, unit trace, rank up to four
    (direction uncertainty). The trace denominator and the diagonal are guarded,
    so the output is always finite and trace 1.
    """

    _TRACE_EPS = 1e-8
    _DIAG_FLOOR = 1e-4

    def __init__(self, hidden: int = HIDDEN, width: int = 256, depth: int = 2):
        super().__init__()
        layers = [nn.Linear(hidden, width), nn.GELU()]
        for _ in range(int(depth) - 1):
            layers += [nn.Linear(width, width), nn.GELU()]
        self.trunk = nn.Sequential(*layers)
        self.shape_head = nn.Linear(width, 2 * len(_OFF) + len(_DIAG))
        self.gain_head = nn.Linear(width, 1)
        with torch.no_grad():
            self.shape_head.weight.mul_(0.1)
            self.shape_head.bias.zero_()
            self.shape_head.bias[len(_OFF):2 * len(_OFF)] = 1.0   # diagonal softplus(1)
            self.gain_head.weight.mul_(0.1)
            self.gain_head.bias.zero_()

    def factor(self, raw):
        batch, links = raw.shape[0], raw.shape[1]
        diagonal = torch.nn.functional.softplus(raw[..., :len(_DIAG)]) + self._DIAG_FLOOR
        lower_real = raw[..., len(_DIAG):len(_DIAG) + len(_OFF)]
        lower_imag = raw[..., len(_DIAG) + len(_OFF):len(_DIAG) + 2 * len(_OFF)]
        factor = torch.zeros(batch, links, N_PORT, N_PORT, dtype=torch.complex64,
                             device=raw.device)
        for index, (row, column) in enumerate(_DIAG):
            factor[..., row, column] = diagonal[..., index].to(torch.complex64)
        for index, (row, column) in enumerate(_OFF):
            factor[..., row, column] = torch.complex(
                lower_real[..., index].to(torch.float32),
                lower_imag[..., index].to(torch.float32))
        return factor

    def forward(self, hidden: torch.Tensor):
        """``hidden`` [B, 80, HIDDEN] -> shape [B, 8, 8, 4, 4] complex64, log gain [B, 8, 8]."""
        features = self.trunk(hidden[:, :N_LINK])
        factor = self.factor(self.shape_head(features))
        numerator = factor @ factor.mH
        trace = numerator.diagonal(dim1=-2, dim2=-1).sum(-1).real.clamp_min(self._TRACE_EPS)
        shape = numerator / trace[..., None, None]
        log_gain = self.gain_head(features).squeeze(-1)
        return (shape.reshape(hidden.shape[0], N_RX, N_TX, N_PORT, N_PORT),
                log_gain.reshape(hidden.shape[0], N_RX, N_TX))


class DirectionModel(nn.Module):
    """Tokenizer -> frozen Inkling backbone -> last-layer read head (no bypass)."""

    def __init__(self, model_config: ModelConfig, backbone, head_width: int = 256,
                 head_depth: int = 2):
        super().__init__()
        self.config = model_config
        self.tokenizer = EventTokenizer(model_config)
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.head = DirectionHead(model_config.hidden, head_width, head_depth)

    def forward(self, batch: dict):
        device = backbone_device(self.backbone)
        embeds = self.tokenizer(batch).to(device)
        hidden = self.backbone(embeds).float()
        return self.head(hidden)

    def trainable_parameters(self):
        return list(self.tokenizer.parameters()) + list(self.head.parameters())


# ---------------------------------------------------------------------------
# Batches and losses
# ---------------------------------------------------------------------------
def collate(windows, device, with_labels: bool = True):
    frames = [w.frame for w in windows]
    batch = {key: value.to(device) if torch.is_tensor(value) else value
             for key, value in collate_frames(frames).items()}
    packed = {"batch": batch}
    if with_labels:
        stacked = lambda name: torch.from_numpy(np.stack([getattr(w, name) for w in windows])).to(device)
        packed.update(shape_hist=stacked("shape_hist"), log_gain=stacked("log_gain"),
                      hist_positive=stacked("hist_positive"), shape_true=stacked("shape_true"),
                      true_positive=stacked("true_positive"), candidates=stacked("candidates"))
    return packed


def reconstruction_loss(shape_pred, log_gain_pred, packed, gain_mean, gain_std,
                        config: DirectionConfig):
    positive = packed["hist_positive"]
    if not bool(positive.any()):
        return torch.zeros((), device=shape_pred.device), {"shape": 0.0, "gain": 0.0,
                                                           "gain_raw_rmse": 0.0}
    shape_error = (shape_pred - packed["shape_hist"]).abs().square().sum(-1).sum(-1)
    shape_loss = shape_error[positive].mean()
    target = (packed["log_gain"] - gain_mean) / gain_std
    gain_error = (log_gain_pred - target).square()
    gain_loss = gain_error[positive].mean()
    total = config.recon_shape_weight * shape_loss + config.recon_gain_weight * gain_loss
    return total, {"shape": float(shape_loss), "gain": float(gain_loss),
                   "gain_raw_rmse": float(gain_error[positive].mean().sqrt() * gain_std)}


def direction_loss(shape_pred, packed, config: DirectionConfig):
    device = shape_pred.device
    valid = packed["true_positive"] & torch.from_numpy(CROSS_MASK[None]).to(device)
    if not bool(valid.any()):
        return torch.zeros((), device=device), {"shape_rmse": 0.0, "leakage_abs": 0.0,
                                                "shape": 0.0, "leakage": 0.0}
    difference = shape_pred - packed["shape_true"]
    shape_error = difference.abs().square().sum(-1).sum(-1)
    shape_loss = shape_error[valid].mean()
    candidates = packed["candidates"]
    values = torch.einsum("brjka,brjab,brjkb->brjk", candidates.conj(), difference,
                          candidates).real
    leakage_squared = values.square()
    leakage_loss = leakage_squared[valid].mean()
    total = (config.direction_shape_weight * shape_loss
             + config.leakage_weight * leakage_loss)
    return total, {"shape": float(shape_loss), "leakage": float(leakage_loss),
                   "shape_rmse": float(shape_error[valid].mean().sqrt()),
                   "leakage_abs": float(leakage_squared[valid].mean().sqrt())}


# ---------------------------------------------------------------------------
# Model construction, standardizer, checkpoints
# ---------------------------------------------------------------------------
def build_model(config: DirectionConfig, device, backbone=None):
    if backbone is None:
        from .backbone import InklingBackbone
        backbone = InklingBackbone.load()
    torch.manual_seed(config.seed)
    model = DirectionModel(ModelConfig(k_events=config.k_events), backbone,
                           head_width=config.head_width, head_depth=config.head_depth)
    model.tokenizer.to(device)
    model.head.to(device)
    model.backbone.eval()
    return model


def fit_standardizer(model, entries, config: DirectionConfig):
    standardizer = model.tokenizer.standardizer
    standardizer.reset()
    started = time.perf_counter()
    total = 0
    for entry in entries:
        with RouteTrajectory(ROOT / entry["path"]) as traj:
            for decision in DEV_DECISIONS:
                frame = traj.frame_input(decision, config.k_events, strict_window=True)
                standardizer.fit(frame.events, frame.valid)
                total += 1
    standardizer.finalize()
    return total, time.perf_counter() - started


def task_optimizer(model, config: DirectionConfig):
    return torch.optim.AdamW(
        [{"params": model.tokenizer.parameters(), "lr": config.tokenizer_lr},
         {"params": model.head.parameters(), "lr": config.head_lr}],
        weight_decay=config.weight_decay)


def save_checkpoint(path, model, optimizer, config: DirectionConfig, state: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(format_version=1, base_revision=INKLING_REVISION,
                   config=config.to_dict(), tokenizer=model.tokenizer.state_dict(),
                   head=model.head.state_dict(), optimizer=optimizer.state_dict(),
                   state=state)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = DirectionConfig.from_dict(payload["config"])
    model.tokenizer.load_state_dict(payload["tokenizer"])
    model.head.load_state_dict(payload["head"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return config, payload["state"]


# ---------------------------------------------------------------------------
# Forward / evaluation
# ---------------------------------------------------------------------------
def forward_windows(model, windows, device, micro_batch: int):
    """Forward all windows; returns shape [N,8,8,4,4] complex64 and log gain [N,8,8]."""
    model.eval()
    shapes, gains = [], []
    with torch.no_grad():
        for start in range(0, len(windows), micro_batch):
            chunk = windows[start:start + micro_batch]
            packed = collate(chunk, device, with_labels=False)
            shape, gain = model(packed["batch"])
            shapes.append(shape.detach().cpu().numpy())
            gains.append(gain.detach().cpu().numpy())
    return np.concatenate(shapes), np.concatenate(gains)


def _link_mask(positive, mask):
    return positive & mask[None]


def shape_error_stats(pred, target, positive, mask):
    difference = pred - target
    frobenius = np.sqrt(np.sum(np.abs(difference) ** 2, axis=(-2, -1)))
    selected = _link_mask(positive, mask)
    if not selected.any():
        return dict(count=0, frobenius_mean=None, frobenius_mse=None)
    return dict(count=int(selected.sum()),
                frobenius_mean=float(frobenius[selected].mean()),
                frobenius_mse=float((frobenius[selected] ** 2).mean()))


def leakage_error_stats(pred, target, candidates, positive, mask):
    difference = pred - target
    values = np.einsum("brjka,brjab,brjkb->brjk", candidates.conj(), difference,
                       candidates).real
    selected = np.broadcast_to(_link_mask(positive, mask)[..., None], values.shape)
    if not selected.any():
        return dict(mean_abs=None, mean_squared=None)
    return dict(mean_abs=float(np.abs(values[selected]).mean()),
                mean_squared=float((values[selected] ** 2).mean()))


def gain_error_stats(gain_pred, gain_target, gain_mean, gain_std, positive, mask):
    selected = _link_mask(positive, mask)
    if not selected.any():
        return dict(count=0, rmse_log_trace=None)
    raw_pred = gain_pred * gain_std + gain_mean
    error = raw_pred - gain_target
    return dict(count=int(selected.sum()),
                rmse_log_trace=float(np.sqrt((error[selected] ** 2).mean())))


def controlled_route_beams(dev_windows, shape_pred):
    """Run the archived diagnostic solver on the controlled Gram for every frame.

    ``shape_pred`` [N,8,8,4,4] is in canonical order; direct links and traces are
    kept from the history Gram and only the 56 cross shapes are replaced.
    Returns per-window beams [N,8,4] (original Tx order) and WSR [N].
    """
    from d2d_beamforming.metrics import score_physical

    beams = np.zeros((len(dev_windows), N_TX, N_PORT), np.complex128)
    wsr = np.zeros(len(dev_windows), np.float64)
    groups = {}
    for index, window in enumerate(dev_windows):
        groups.setdefault(window.route_index, []).append(index)
    for indices in groups.values():
        indices = sorted(indices, key=lambda i: dev_windows[i].decision)
        group = [dev_windows[i] for i in indices]
        q_hist = np.stack([w.q_hist for w in group])
        orders = np.stack([w.order for w in group])
        predicted = np.stack([shape_pred[i] for i in indices])
        weights = np.asarray(group[0].weights_original, np.float64)
        gram = sh.controlled_gram(q_hist, predicted, orders)
        refined = sh.solve_candidates(gram, weights)[1]
        truth = np.stack([w.truth for w in group]).astype(np.complex128)
        _, frame_wsr, _ = score_physical(truth, np.sqrt(TX_POWER) * refined, weights,
                                         group[0].noise_w)
        for position, window_index in enumerate(indices):
            beams[window_index] = refined[position]
            wsr[window_index] = frame_wsr[position]
    return beams, wsr


def true_leakage_summary(beams, dev_windows, shape_pred):
    """Compare predicted and true interference leakage of the solved beams.

    For every cross link and frame, ``pred = tr(Q_hist[r,j]) * w_j^H S_pred[r,j] w_j``
    (the solver's pilot-power-normalised interference units) and
    ``true = (TX_POWER / noise_w) * |h[r,j] @ w_j|^2`` (same units, since the
    history Gram is scaled by ``TX_POWER / noise_w``).
    """
    predicted, actual = [], []
    for index, window in enumerate(dev_windows):
        truth = window.truth.astype(np.complex128)
        trace = np.trace(window.q_hist, axis1=-2, axis2=-1).real
        scale = TX_POWER / window.noise_w
        for rx in range(N_RX):
            for tx in range(N_TX):
                if rx == tx:
                    continue
                beam = beams[index, tx]
                actual_value = scale * abs(truth[rx, tx] @ beam) ** 2
                predicted_value = trace[rx, tx] * (
                    beam.conj() @ shape_pred[index, rx, tx] @ beam).real
                predicted.append(float(predicted_value))
                actual.append(float(actual_value))
    predicted = np.asarray(predicted)
    actual = np.asarray(actual)
    correlation = float(np.corrcoef(predicted, actual)[0, 1]) if predicted.std() > 0 else None
    low_predicted = predicted <= np.quantile(predicted, 0.25)
    return dict(predicted_mean=float(predicted.mean()), true_mean=float(actual.mean()),
                mean_abs_error=float(np.abs(predicted - actual).mean()),
                correlation=correlation,
                true_leakage_where_predicted_low=float(actual[low_predicted].mean()),
                predicted_mean_where_predicted_low=float(predicted[low_predicted].mean()))


def first_frame_reuse_wsr(dev_windows, beams):
    """WSR when every trajectory reuses its first-frame controlled beam for all frames."""
    from d2d_beamforming.metrics import score_physical

    values = np.zeros(len(dev_windows), np.float64)
    groups = {}
    for index, window in enumerate(dev_windows):
        groups.setdefault(window.route_index, []).append(index)
    for indices in groups.values():
        indices = sorted(indices, key=lambda i: dev_windows[i].decision)
        first = beams[indices[0]]
        group = [dev_windows[i] for i in indices]
        truth = np.stack([w.truth for w in group]).astype(np.complex128)
        weights = np.asarray(group[0].weights_original, np.float64)
        physical = np.sqrt(TX_POWER) * np.broadcast_to(first, (len(group), N_TX, N_PORT))
        _, frame_wsr, _ = score_physical(truth, physical, weights, group[0].noise_w)
        for position, index in enumerate(indices):
            values[index] = frame_wsr[position]
    return values


def map_equal(dev_windows, values):
    """Trajectory mean first, then equal-weight map mean."""
    routes = {}
    for window, value in zip(dev_windows, values):
        routes.setdefault((window.map_id, window.route_index), []).append(float(value))
    map_means = {}
    for (map_id, _route), route_values in routes.items():
        map_means.setdefault(map_id, []).append(float(np.mean(route_values)))
    per_map = {str(map_id): float(np.mean(v)) for map_id, v in map_means.items()}
    return float(np.mean(list(per_map.values()))), per_map


def evaluate_dev(model, dev_windows, config: DirectionConfig, device, gain_stats,
                 out_dir: Path, tag: str, beam_path: Path, baseline_per_map: dict,
                 baseline_mean: float):
    """Full dev evaluation at one checkpoint."""
    started = time.perf_counter()
    shape_pred, gain_pred = forward_windows(model, dev_windows, device, config.dev_micro_batch)
    shape_hist = np.stack([w.shape_hist for w in dev_windows])
    log_gain = np.stack([w.log_gain for w in dev_windows])
    hist_positive = np.stack([w.hist_positive for w in dev_windows])
    shape_true = np.stack([w.shape_true for w in dev_windows])
    true_positive = np.stack([w.true_positive for w in dev_windows])
    candidates = np.stack([w.candidates for w in dev_windows])
    gain_mean, gain_std = gain_stats

    # 1. history-Gram reconstruction (direct vs interference reported separately)
    reconstruction = {}
    for name, mask in (("direct", DIRECT_MASK), ("cross", CROSS_MASK)):
        reconstruction[name] = dict(
            shape=shape_error_stats(shape_pred, shape_hist, hist_positive, mask),
            gain=gain_error_stats(gain_pred, log_gain, gain_mean, gain_std,
                                  hist_positive, mask))

    # 2. next-frame direction error, model vs the history-shape baseline
    direction = {
        "model": dict(shape=shape_error_stats(shape_pred, shape_true, true_positive, CROSS_MASK),
                      leakage=leakage_error_stats(shape_pred, shape_true, candidates,
                                                  true_positive, CROSS_MASK)),
        "history_baseline": dict(
            shape=shape_error_stats(shape_hist, shape_true, true_positive, CROSS_MASK),
            leakage=leakage_error_stats(shape_hist, shape_true, candidates,
                                        true_positive, CROSS_MASK)),
    }
    direction["shape_improvement"] = (
        direction["history_baseline"]["shape"]["frobenius_mse"]
        - direction["model"]["shape"]["frobenius_mse"])
    direction["leakage_improvement"] = (
        direction["history_baseline"]["leakage"]["mean_squared"]
        - direction["model"]["leakage"]["mean_squared"])

    # 3. controlled solver: replace only the interference directions
    model_beams, model_wsr = controlled_route_beams(dev_windows, shape_pred)
    baseline_beams, baseline_wsr = controlled_route_beams(dev_windows, shape_hist)
    model_mean, model_per_map = map_equal(dev_windows, model_wsr)
    baseline_now, baseline_now_per_map = map_equal(dev_windows, baseline_wsr)
    if abs(baseline_now - baseline_mean) > 1e-6:
        raise AssertionError(f"controlled history baseline drifted: {baseline_now} != {baseline_mean}")
    paired = {str(map_id): model_per_map[str(map_id)] - baseline_per_map[str(map_id)]
              for map_id in baseline_per_map}
    maps_improved = int(sum(1 for value in paired.values() if value > 0))

    # 4. failure-analysis helpers
    reuse_values = first_frame_reuse_wsr(dev_windows, model_beams)
    reuse_mean, reuse_per_map = map_equal(dev_windows, reuse_values)
    leakage_summary = true_leakage_summary(model_beams, dev_windows, shape_pred)
    baseline_leakage_summary = true_leakage_summary(baseline_beams, dev_windows, shape_hist)

    result = dict(
        tag=tag, frames=len(dev_windows), maps=8, delivery_assumption="ideal",
        controlled_wsr=dict(
            map_equal=model_mean, per_map=model_per_map,
            baseline_map_equal=baseline_now, baseline_per_map=baseline_per_map,
            map_equal_delta=model_mean - baseline_mean,
            paired_map_delta=paired, maps_improved=maps_improved, maps_total=len(paired)),
        reconstruction=reconstruction, direction=direction,
        first_frame_reuse_wsr=dict(map_equal=reuse_mean, per_map=reuse_per_map),
        leakage_analysis=dict(model=leakage_summary, baseline=baseline_leakage_summary),
        elapsed_s=time.perf_counter() - started,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"dev-{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    beam_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        beam_path,
        map_id=np.array([w.map_id for w in dev_windows], np.int64),
        route=np.array([w.route_index for w in dev_windows], np.int64),
        decision_frame=np.array([w.decision for w in dev_windows], np.int64),
        send_frame=np.array([w.decision + 1 for w in dev_windows], np.int64),
        beam=model_beams.astype(np.complex64),
        wsr=model_wsr, baseline_wsr=baseline_wsr,
        shape_pred=shape_pred.astype(np.complex64))
    return result


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
def sanity_strict_masking():
    entries = train_entries()
    with RouteTrajectory(ROOT / entries[0]["path"]) as traj:
        decision = 43
        standard = traj.raw_frame_features(decision, 4)
        strict = traj.raw_frame_features(decision, 4, strict_window=True)
    from .schema import D_SHAPE, D_STRENGTH, HAS_PREV, INTERVAL
    same_past = np.array_equal(standard.events[:, :, :3], strict.events[:, :, :3])
    strict_slot_clean = bool(np.all(strict.events[:, :, 3, D_SHAPE] == 0)
                             and np.all(strict.events[:, :, 3, D_STRENGTH] == 0)
                             and np.all(strict.events[:, :, 3, INTERVAL] == 0)
                             and not strict.has_prev[:, :, 3].any())
    standard_reads_fifth = bool(standard.has_prev[:, :, 3].any())
    report = dict(
        strict_slots_equal_for_three_newest=same_past,
        standard_oldest_slot_reads_fifth_observation=standard_reads_fifth,
        strict_oldest_slot_has_no_diff_and_no_prev=strict_slot_clean,
        strict_has_prev_slots=int(strict.has_prev.sum()),
        standard_has_prev_slots=int(standard.has_prev.sum()))
    assert same_past, "strict masking must not change the three newest events"
    assert standard_reads_fifth, "standard K=4 window is expected to read a fifth observation"
    assert strict_slot_clean, "strict window must not read the fifth observation"
    return report


def sanity_history_path(dev_windows):
    shape_hist = np.stack([w.shape_hist for w in dev_windows])
    _, history_wsr = controlled_route_beams(dev_windows, shape_hist)
    history_mean, _ = map_equal(dev_windows, history_wsr)
    assert abs(history_mean - BASELINE_HISTORY_WSR) < 1e-5, (
        f"history-direction path {history_mean} != {BASELINE_HISTORY_WSR}")
    return dict(history_direction_wsr=history_mean, expected_history=BASELINE_HISTORY_WSR)


def sanity_leak_check(config: DirectionConfig, device):
    """Scoring truth h_f must not influence S_pred or the controlled beams."""
    entries = dev_entries()
    windows = [(0, decision) for decision in DEV_DECISIONS]
    clean = prepare_windows(entries, windows, config.k_events, include_truth=True)
    corrupted = prepare_windows(entries, windows, config.k_events, include_truth=True,
                                corrupt_truth=True)
    model = build_model(config, device)
    shape_clean, gain_clean = forward_windows(model, clean, device, config.dev_micro_batch)
    shape_corrupt, gain_corrupt = forward_windows(model, corrupted, device,
                                                  config.dev_micro_batch)
    same_shape = np.array_equal(shape_clean, shape_corrupt)
    same_gain = np.array_equal(gain_clean, gain_corrupt)
    beams_a, wsr_a = controlled_route_beams(clean, shape_clean)
    beams_b, wsr_b = controlled_route_beams(corrupted, shape_clean)
    same_beams = np.array_equal(beams_a, beams_b)
    different_scores = not np.allclose(wsr_a, wsr_b)
    report = dict(s_pred_identical=same_shape, log_gain_identical=same_gain,
                  controlled_beams_identical=same_beams,
                  scores_change_when_truth_changes=different_scores,
                  mean_wsr_clean=float(wsr_a.mean()), mean_wsr_corrupt=float(wsr_b.mean()))
    assert same_shape and same_gain and same_beams
    assert different_scores, "corrupting h_f must change the scored WSR"
    return report


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _update(model, optimizer, windows, config: DirectionConfig, device, phase: str,
            gain_stats):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro = config.micro_batch
    chunks = [windows[start:start + micro] for start in range(0, len(windows), micro)]
    totals, sums = 0.0, {}
    for chunk in chunks:
        packed = collate(chunk, device)
        shape_pred, gain_pred = model(packed["batch"])
        if phase == "warmup":
            loss, parts = reconstruction_loss(shape_pred, gain_pred, packed,
                                              gain_stats[0], gain_stats[1], config)
        else:
            loss, parts = direction_loss(shape_pred, packed, config)
        (loss / len(chunks)).backward()
        totals += float(loss) / len(chunks)
        for key, value in parts.items():
            sums[key] = sums.get(key, 0.0) + value / len(chunks)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), config.grad_clip)
    optimizer.step()
    return totals, sums, float(grad_norm)


def _consume_windows(state, phase, count):
    state.setdefault("phase", phase)
    if phase == "warmup":
        state["warmup_done"] = state.get("warmup_done", 0) + count
    else:
        state["pred_windows_seen"] = state.get("pred_windows_seen", 0) + count
    state["updates"] = state.get("updates", 0) + 1


def train(config: DirectionConfig, out_dir, resume=None, stop_after=None, verbose=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    started = time.perf_counter()
    entries = train_entries()
    dev = dev_entries()
    schedule = build_schedule(config)
    (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2),
                                         encoding="utf-8")

    if resume:
        prior = torch.load(Path(resume), map_location="cpu", weights_only=False)
        config = DirectionConfig.from_dict(prior["config"])
    model = build_model(config, device)
    optimizer = task_optimizer(model, config)
    state = dict(phase="warmup", warmup_done=0, pred_windows_seen=0, updates=0,
                 dev_history=[], windows_seen_total=0)
    if resume:
        config, state = load_checkpoint(Path(resume), model, optimizer)
        print(f"resumed from {resume}: {json.dumps(state, sort_keys=True)[:400]}", flush=True)
        (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2),
                                             encoding="utf-8")
    if resume:
        total_frames, fit_time = 0, 0.0
        print("standardizer restored from the checkpoint (no refit)", flush=True)
    else:
        total_frames, fit_time = fit_standardizer(model, entries, config)
        print(f"standardizer fit on {total_frames} strict-four-observation train frames "
              f"in {fit_time:.1f}s", flush=True)

    training_windows = prepare_windows(entries, schedule, config.k_events, verbose=True)
    gain_stats = gain_statistics(training_windows)
    state["gain_stats"] = [float(gain_stats[0]), float(gain_stats[1])]
    print(f"gain statistics: mean {gain_stats[0]:.4f} std {gain_stats[1]:.4f} "
          f"over {sum(int(w.hist_positive.sum()) for w in training_windows)} links",
          flush=True)
    dev_windows = prepare_windows(dev, dev_windows_for(dev), config.k_events,
                                  include_truth=True, verbose=False)
    print(f"dev windows prepared: {len(dev_windows)} frames, 8 maps", flush=True)

    # Baseline (history directions) must reproduce the registered 22.0730 exactly.
    shape_hist = np.stack([w.shape_hist for w in dev_windows])
    _, baseline_wsr = controlled_route_beams(dev_windows, shape_hist)
    baseline_mean, baseline_per_map = map_equal(dev_windows, baseline_wsr)
    if abs(baseline_mean - BASELINE_HISTORY_WSR) > 1e-5:
        raise AssertionError(f"baseline mismatch {baseline_mean} != {BASELINE_HISTORY_WSR}")
    print(f"controlled history-direction baseline reproduced: {baseline_mean:.6f} bit/s/Hz",
          flush=True)

    def run_eval(tag: str):
        result = evaluate_dev(model, dev_windows, config, device, gain_stats, out_dir / "scores",
                              tag, out_dir / "beams" / f"beams-{tag}.npz", baseline_per_map,
                              baseline_mean)
        state.setdefault("dev_history", []).append(dict(
            tag=tag, frames=result["frames"],
            controlled_wsr=result["controlled_wsr"]["map_equal"],
            delta=result["controlled_wsr"]["map_equal_delta"],
            maps_improved=result["controlled_wsr"]["maps_improved"],
            shape_frobenius_mse=result["direction"]["model"]["shape"]["frobenius_mse"],
            history_shape_frobenius_mse=result["direction"]["history_baseline"]["shape"]["frobenius_mse"],
            leakage_mse=result["direction"]["model"]["leakage"]["mean_squared"],
            history_leakage_mse=result["direction"]["history_baseline"]["leakage"]["mean_squared"]))
        print(f"  [dev {tag}] controlled WSR {result['controlled_wsr']['map_equal']:.4f} "
              f"(delta {result['controlled_wsr']['map_equal_delta']:+.4f}, "
              f"maps improved {result['controlled_wsr']['maps_improved']}/8, "
              f"shape fmse {result['direction']['model']['shape']['frobenius_mse']:.5f} "
              f"vs history {result['direction']['history_baseline']['shape']['frobenius_mse']:.5f}, "
              f"leak mse {result['direction']['model']['leakage']['mean_squared']:.5f} "
              f"vs history {result['direction']['history_baseline']['leakage']['mean_squared']:.5f})",
              flush=True)
        return result

    def checkpoint(tag: str, path: Path):
        save_checkpoint(path, model, optimizer, config, dict(state))
        print(f"  saved {path}", flush=True)

    warmup = training_windows[:config.warmup_windows]
    prediction = training_windows[config.warmup_windows:
                                  config.warmup_windows + config.prediction_windows]
    checkpoint_paths = {}

    if state["warmup_done"] < len(warmup):
        print(f"stage 1: reconstruction warm-up on {len(warmup)} windows "
              f"(effective batch {config.effective_batch})", flush=True)
        while state["warmup_done"] < len(warmup):
            start = state["warmup_done"]
            stop = min(start + config.effective_batch, len(warmup))
            if stop - start < config.effective_batch:
                break
            loss, parts, grad = _update(model, optimizer, warmup[start:stop], config, device,
                                        "warmup", gain_stats)
            _consume_windows(state, "warmup", stop - start)
            state["windows_seen_total"] = state.get("windows_seen_total", 0) + stop - start
            if verbose:
                print(f"  warmup update {state['updates']:4d}  windows "
                      f"{state['warmup_done']:4d}/{len(warmup)}  loss {loss:.5f}  "
                      f"shape {parts['shape']:.5f}  gain {parts['gain']:.4f}  "
                      f"grad {grad:.3g}", flush=True)
        checkpoint_paths["recon"] = out_dir / "checkpoints" / "recon-0256.pt"
        checkpoint("recon-0256", checkpoint_paths["recon"])
        run_eval("recon")

    print(f"stage 2: next-frame interference-direction prediction on "
          f"{len(prediction)} windows", flush=True)
    target_windows = min(len(prediction), config.prediction_windows)
    if stop_after is not None:
        target_windows = min(target_windows, state["pred_windows_seen"] + stop_after)
    while state["pred_windows_seen"] < target_windows:
        start = state["pred_windows_seen"]
        stop = min(start + config.effective_batch, target_windows)
        if stop - start < config.effective_batch:
            break
        loss, parts, grad = _update(model, optimizer, prediction[start:stop], config, device,
                                    "direction", gain_stats)
        _consume_windows(state, "direction", stop - start)
        state["windows_seen_total"] = state.get("windows_seen_total", 0) + stop - start
        if verbose:
            print(f"  direction update {state['updates']:4d}  windows "
                  f"{state['pred_windows_seen']:4d}/{len(prediction)}  loss {loss:.5f}  "
                  f"shape_rmse {parts['shape_rmse']:.4f}  leak_abs {parts['leakage_abs']:.4f}  "
                  f"grad {grad:.3g}", flush=True)
        seen = state["pred_windows_seen"]
        if seen in config.checkpoint_windows:
            tag = f"pred-{seen:04d}"
            checkpoint_paths[tag] = out_dir / "checkpoints" / f"{tag}.pt"
            checkpoint(tag, checkpoint_paths[tag])
            run_eval(tag)
            save_checkpoint(checkpoint_paths[tag], model, optimizer, config, dict(state))
    final_path = out_dir / "checkpoints" / "final.pt"
    save_checkpoint(final_path, model, optimizer, config, dict(state))
    print(f"training finished: {state['updates']} updates, "
          f"{state['warmup_done']} warm-up + {state['pred_windows_seen']} prediction windows, "
          f"{time.perf_counter() - started:.1f}s", flush=True)
    (out_dir / "train-summary.json").write_text(json.dumps(dict(
        state=state, config=config.to_dict(), elapsed_s=time.perf_counter() - started,
        checkpoints={k: str(v) for k, v in checkpoint_paths.items()}), indent=2),
        encoding="utf-8")
    return model, state


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_sanity(args):
    report = {}
    device = torch.device("cuda")
    print("checking strict four-observation masking ...", flush=True)
    report["strict_masking"] = sanity_strict_masking()
    print(json.dumps(report["strict_masking"], indent=2), flush=True)
    entries = dev_entries()
    print("building dev windows for path checks ...", flush=True)
    dev = prepare_windows(entries, dev_windows_for(entries), K_EVENTS, include_truth=True)
    print("checking controlled history path ...", flush=True)
    report["history_path"] = sanity_history_path(dev)
    print(json.dumps(report["history_path"], indent=2), flush=True)
    print("checking truth leakage into S_pred ...", flush=True)
    report["leak_check"] = sanity_leak_check(DirectionConfig(), device)
    print(json.dumps(report["leak_check"], indent=2), flush=True)
    out = Path(args.out) if args.out else ROOT / "results/inkling/direction-attribution-s0/sanity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"sanity report written to {out}")


def _cmd_train(args):
    config = DirectionConfig(seed=args.seed)
    if args.warmup:
        config.warmup_windows = args.warmup
    if args.prediction:
        config.prediction_windows = args.prediction
    if args.checkpoints:
        config.checkpoint_windows = tuple(int(x) for x in args.checkpoints.split(","))
    if args.effective_batch:
        config.effective_batch = args.effective_batch
    if args.micro_batch:
        config.micro_batch = args.micro_batch
    if args.tokenizer_lr:
        config.tokenizer_lr = args.tokenizer_lr
    if args.head_lr:
        config.head_lr = args.head_lr
    if args.leakage_weight:
        config.leakage_weight = args.leakage_weight
    train(config, args.out, resume=args.resume, stop_after=args.stop_after)


def _cmd_eval(args):
    device = torch.device("cuda")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = DirectionConfig.from_dict(payload["config"])
    model = build_model(config, device)
    model.tokenizer.load_state_dict(payload["tokenizer"])
    model.head.load_state_dict(payload["head"])
    state = payload["state"]
    if "gain_stats" in state:
        gain_stats = tuple(state["gain_stats"])
    else:
        entries = train_entries()
        sample = prepare_windows(entries, [(i * 40, 43) for i in range(8)], config.k_events)
        gain_stats = gain_statistics(sample)
    dev = dev_entries()
    dev_windows = prepare_windows(dev, dev_windows_for(dev), config.k_events,
                                  include_truth=True)
    shape_hist = np.stack([w.shape_hist for w in dev_windows])
    _, baseline_wsr = controlled_route_beams(dev_windows, shape_hist)
    baseline_mean, baseline_per_map = map_equal(dev_windows, baseline_wsr)
    out = Path(args.out)
    tag = args.tag or Path(args.checkpoint).stem
    result = evaluate_dev(model, dev_windows, config, device, gain_stats, out, tag,
                          out / "beams" / f"beams-{tag}.npz", baseline_per_map, baseline_mean)
    print(json.dumps({key: result[key] for key in
                      ("tag", "controlled_wsr", "first_frame_reuse_wsr", "leakage_analysis",
                       "direction", "reconstruction")}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sanity = commands.add_parser("sanity", help="strict masking, controlled-path and leak checks")
    sanity.add_argument("--out", default="")
    sanity.set_defaults(func=_cmd_sanity)
    train_cmd = commands.add_parser("train", help="train the direction head on the real backbone")
    train_cmd.add_argument("--out", default="results/inkling/direction-attribution-s0")
    train_cmd.add_argument("--resume", default="")
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--warmup", type=int, default=256)
    train_cmd.add_argument("--prediction", type=int, default=1024)
    train_cmd.add_argument("--checkpoints", default="128,256,512,1024")
    train_cmd.add_argument("--effective-batch", type=int, default=8)
    train_cmd.add_argument("--micro-batch", type=int, default=2)
    train_cmd.add_argument("--tokenizer-lr", type=float, default=1e-3)
    train_cmd.add_argument("--head-lr", type=float, default=2e-3)
    train_cmd.add_argument("--leakage-weight", type=float, default=5.0)
    train_cmd.add_argument("--stop-after", type=int, default=None,
                           help="optional smoke limit on prediction windows")
    train_cmd.set_defaults(func=_cmd_train)
    eval_cmd = commands.add_parser("eval", help="evaluate one checkpoint on the dev panel")
    eval_cmd.add_argument("--checkpoint", required=True)
    eval_cmd.add_argument("--out", required=True)
    eval_cmd.add_argument("--tag", default="")
    eval_cmd.set_defaults(func=_cmd_eval)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
