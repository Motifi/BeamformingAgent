"""Shared panel and causal clock for the CSI-age / solver comparison round.

Both experiment groups use the SAME 512 data opportunities: 8 development maps,
2 routes per map, send frames ``f = 32..63``. Every method is scored on exactly
the same ``(map, route, f)`` triples with ``score_physical`` on the true
``H[f]``; per-route means are averaged first and maps are weighted equally.

Timing convention (identical to the repository scorer and to
``results/inkling/diagnostics/analyze_scheduling_horizon.py``):

  * frame period 12 ms, frames are indexed ``0..63`` and ``time[i] = i * 0.012``;
  * a pilot sampled at ``s`` for link ``(r, j)`` is readable at decision frame
    ``d`` only when ``s >= 0``, ``s % period[r, j] == 0`` and
    ``s + delay[r, j] <= d``;
  * a target send frame ``f`` is paired with a decision (information cutoff)
    ``d = f - lead``; the scheduling lead is ``12 * lead`` ms;
  * the age of an observation at the send frame is ``12 * (f - s)`` ms.

Group 1 (perfect instantaneous CSI) uses ``lead = 0``: both solvers receive
``H[f]`` itself. Group 2 uses ``lead in LEADS`` and both methods read exactly
the same four newest delivered observations per link (no fifth observation).

Axis conventions: raw ``h`` and ``pilot_obs`` are complex
``[frame, Rx, Tx, port]``; ``h[r, j]`` is a complex *row* channel over the four
Tx ports; a beam is complex ``W[Tx, port]`` with ``sum |W[j]|^2 = TX_POWER``
watt; received power is ``|h[r, j] @ W[j]|^2`` (no conjugation of ``h``).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import FRAME_SECONDS, TX_POWER, data_path, panel as registered_panel

ROOT = Path(__file__).resolve().parent.parent

N_RX = 8
N_TX = 8
N_PORT = 4
FRAME_MS = FRAME_SECONDS * 1e3

FIRST_SEND = 32
LAST_SEND = 63
SEND_FRAMES = np.arange(FIRST_SEND, LAST_SEND + 1)
SEND_FRAMES.setflags(write=False)

# Scheduling lead in frames: d = f - lead, i.e. 12/24/48/96 ms.
LEADS = (1, 2, 4, 8)
LEAD_MS = tuple(int(FRAME_MS * lead) for lead in LEADS)
# Pure-aging diagnostic offsets k in frames, i.e. 0/12/24/48/96 ms of staleness.
AGING_OFFSETS = (0, 1, 2, 4, 8)
K_OBSERVATIONS = 4


def diagnostic_leads(selection=None):
    """Validate an ordered subset of the four registered asynchronous leads."""
    selected = LEADS if selection is None else tuple(selection)
    if not selected or len(set(selected)) != len(selected) or any(k not in LEADS for k in selected):
        raise ValueError(f"choose distinct scheduling leads from {LEADS}, got {selected}")
    return selected


WHITELIST_KEYS = ("pilot_obs", "time", "period", "delay", "pilot_variance",
                  "weights", "noise_w")


def dev_routes():
    """The 16 development routes (8 maps x 2 routes), sorted by (map, route)."""
    return sorted(registered_panel("dev").entries)


def train_routes():
    """The 320 training routes (160 maps x 2 routes)."""
    return sorted(registered_panel("train").entries)


def holdout_routes():
    """The 12 reserved holdout routes. Never read by this experiment."""
    return sorted(registered_panel("holdout").entries)


# ---------------------------------------------------------------------------
# Causal route view: whitelisted inputs only.
# ---------------------------------------------------------------------------
@dataclass
class RouteView:
    """Everything a policy may read for one route (no true channel)."""

    map_id: int
    route: int
    time: np.ndarray          # float64 [T], seconds since route start
    pilot_obs: np.ndarray     # complex128 [T, 8, 8, 4] fresh noisy pilot rows
    period: np.ndarray        # int64 [8, 8] pilot sampling period in frames
    delay: np.ndarray         # int64 [8, 8] feedback delay in frames
    pilot_variance: np.ndarray  # float64 [8, 8] pilot noise variance
    weights: np.ndarray       # float64 [8] Rx rate weights
    noise_w: float
    power_w: float

    @property
    def n_frames(self) -> int:
        return int(self.time.shape[0])

    @classmethod
    def load(cls, path) -> "RouteView":
        with np.load(data_path(ROOT / path), allow_pickle=False) as archive:
            missing = [k for k in WHITELIST_KEYS + ("map_id", "route", "power_w")
                       if k not in archive.files]
            if missing:
                npz_missing = ", ".join(missing)
                raise ValueError(f"{path} lacks whitelisted keys: {npz_missing}")
            view = cls(
                map_id=int(archive["map_id"].reshape(-1)[0]),
                route=int(archive["route"].reshape(-1)[0]),
                time=np.array(archive["time"], dtype=np.float64),
                pilot_obs=np.array(archive["pilot_obs"], dtype=np.complex128),
                period=np.array(archive["period"], dtype=np.int64),
                delay=np.array(archive["delay"], dtype=np.int64),
                pilot_variance=np.array(archive["pilot_variance"], dtype=np.float64),
                weights=np.array(archive["weights"], dtype=np.float64),
                noise_w=float(archive["noise_w"].reshape(-1)[0]),
                power_w=float(archive["power_w"].reshape(-1)[0]),
            )
        view.validate()
        return view

    def validate(self) -> None:
        if self.pilot_obs.shape[1:] != (N_RX, N_TX, N_PORT):
            raise ValueError(f"bad pilot_obs shape {self.pilot_obs.shape}")
        if not np.iscomplexobj(self.pilot_obs):
            raise ValueError("pilot_obs must be complex")
        if self.period.shape != (N_RX, N_TX) or (self.period < 1).any():
            raise ValueError(f"bad period {self.period.shape}")
        if self.delay.shape != (N_RX, N_TX) or (self.delay < 0).any():
            raise ValueError(f"bad delay {self.delay.shape}")
        if self.pilot_variance.shape != (N_RX, N_TX) or (self.pilot_variance <= 0).any():
            raise ValueError(f"bad pilot_variance {self.pilot_variance.shape}")
        if self.weights.shape != (N_RX,) or (self.weights < 0).any():
            raise ValueError(f"bad weights {self.weights.shape}")
        np.testing.assert_allclose(np.diff(self.time), FRAME_SECONDS, atol=1e-10, rtol=0)
        if abs(self.power_w - TX_POWER) > 0:
            raise ValueError(f"route power {self.power_w} != {TX_POWER}")
        if not self.noise_w > 0:
            raise ValueError("noise_w must be positive")

    def with_offset(self, offset: int) -> "RouteView":
        """Time-shift view for causality tests (pilot arrays moved by `offset` frames)."""
        shifted = np.zeros_like(self.pilot_obs)
        if offset >= 0:
            shifted[offset:] = self.pilot_obs[:self.n_frames - offset]
        else:
            shifted[:offset] = self.pilot_obs[-offset:]
        return RouteView(self.map_id, self.route, self.time, shifted, self.period,
                         self.delay, self.pilot_variance, self.weights,
                         self.noise_w, self.power_w)

    def with_pilots(self, pilot_obs: np.ndarray) -> "RouteView":
        return RouteView(self.map_id, self.route, self.time, pilot_obs, self.period,
                         self.delay, self.pilot_variance, self.weights,
                         self.noise_w, self.power_w)


def load_truth(path):
    """True channel ``h`` [T, 8, 8, 4] complex128. Scoring / labels only."""
    with np.load(data_path(ROOT / path), allow_pickle=False) as archive:
        h = np.array(archive["h"], dtype=np.complex128)
    if h.shape[1:] != (N_RX, N_TX, N_PORT) or not np.iscomplexobj(h):
        raise ValueError(f"bad true channel {h.shape}")
    return h


# ---------------------------------------------------------------------------
# Delivered observation window.
# ---------------------------------------------------------------------------
def usable_samples(period, delay, decision):
    """Newest readable sample frame of every link at decision frame d.

    Mirrors ``d2d_inkling.data.RouteTrajectory.usable_samples`` and the
    registered clock ``((f - 1 - delay) // period) * period`` with f = d + 1:
    the newest deliverable sample is the largest multiple of the link's sampling
    period not later than ``d - delay`` (a floor, never ``d - delay`` itself).
    """
    decision = np.asarray(decision, dtype=np.int64)
    period = np.asarray(period, dtype=np.int64)
    delay = np.asarray(delay, dtype=np.int64)
    span = decision - delay
    if (span < 0).any():
        raise ValueError("decision frame precedes every delivered pilot")
    latest = (span // period) * period
    return latest, span // period + 1


@dataclass
class Window:
    """The newest ``K`` delivered observations of every link at cutoff ``d``.

    ``samples[..., 0]`` is the newest observation. ``rows`` are the delivered
    complex pilot rows in raw channel units (the same physical quantity as
    ``h``), so a downstream encoder scales them by ``sqrt(TX_POWER / noise_w)``
    exactly like the repository's conditional-WMMSE posterior normalization.
    """

    map_id: int
    route: int
    target_frame: int
    decision_frame: int
    samples: np.ndarray        # int64 [8, 8, K] newest first
    rows: np.ndarray           # complex128 [8, 8, K, 4]
    valid: np.ndarray          # bool [8, 8, K]
    period: np.ndarray         # int64 [8, 8]
    delay: np.ndarray          # int64 [8, 8]
    pilot_variance: np.ndarray  # float64 [8, 8]
    weights: np.ndarray        # float64 [8]
    noise_w: float

    @property
    def lead(self) -> int:
        return int(self.target_frame - self.decision_frame)

    def ages_ms(self) -> np.ndarray:
        """Age of every delivered observation at the send frame, ms [8, 8, K]."""
        return (self.target_frame - self.samples) * FRAME_MS

    def newest_age_ms(self) -> np.ndarray:
        return self.ages_ms()[..., 0]

    def age_percentiles(self, cross_only: bool = True):
        """P10/P50/P90 of the newest-observation age (ms) over links and frames."""
        age = self.newest_age_ms()
        if cross_only:
            age = age[~np.eye(N_RX, N_TX, dtype=bool)]
        return [float(v) for v in np.percentile(age, [10, 50, 90])]

    def scaled_rows(self) -> np.ndarray:
        """Pilot rows scaled by ``sqrt(TX_POWER / noise_w)`` (conditional mean units)."""
        return self.rows * np.sqrt(TX_POWER / self.noise_w)

    def scaled_variance(self) -> np.ndarray:
        return self.pilot_variance * (TX_POWER / self.noise_w)


def observation_window(view: RouteView, target_frame: int, lead: int,
                       k: int = K_OBSERVATIONS) -> Window:
    """Newest ``k`` delivered observations per link at cutoff ``d = f - lead``.

    Strict window: exactly ``k`` observations are returned, the oldest slot has
    no predecessor diff, and the ``(k+1)``-th newest sample is never read.
    """
    target_frame = int(target_frame)
    decision = target_frame - int(lead)
    rx, tx = np.indices((N_RX, N_TX))
    period = view.period[rx, tx]
    delay = view.delay[rx, tx]
    # Registered causal clock: the newest deliverable sample is the largest
    # grid point not later than the cutoff minus the link's feedback delay.
    latest, _count = usable_samples(period, delay, decision)
    if (latest < 0).any():
        raise ValueError(f"decision frame {decision} precedes a delivered pilot")
    if ((latest - (k - 1) * period) < 0).any():
        raise ValueError(f"decision frame {decision}: fewer than {k} observations")
    samples = latest[..., None] - period[..., None] * np.arange(k)[None, None, :]
    if (samples % period[..., None] != 0).any():
        raise ValueError("sampled pilot index is not on the link's sampling grid")
    if (samples + delay[..., None] > decision).any():
        raise ValueError("a pilot was read before delivery")
    valid = np.ones(samples.shape, dtype=bool)
    rows = view.pilot_obs[samples, rx[..., None], tx[..., None], :]
    if not np.isfinite(rows).all():
        raise ValueError("non-finite delivered pilot")
    return Window(
        map_id=view.map_id, route=view.route, target_frame=target_frame,
        decision_frame=decision, samples=samples.astype(np.int64),
        rows=np.asarray(rows, dtype=np.complex128), valid=valid,
        period=period.astype(np.int64), delay=delay.astype(np.int64),
        pilot_variance=np.array(view.pilot_variance, dtype=np.float64),
        weights=np.array(view.weights, dtype=np.float64), noise_w=float(view.noise_w),
    )


def perfect_window(view: RouteView, target_frame: int, channel_rows: np.ndarray,
                   source_frame: int) -> Window:
    """Single noise-free CSI event standing in for ``H[source_frame]``.

    Used by group 1 (``source_frame = target_frame``, age zero) and by the
    pure-aging diagnostic (``source_frame = target_frame - k``). Only slot 0 is
    valid; slots 1..K-1 are masked, and ``rows`` carries the exact channel.
    """
    target_frame, source_frame = int(target_frame), int(source_frame)
    shape = (N_RX, N_TX, K_OBSERVATIONS)
    samples = np.full(shape, source_frame, dtype=np.int64)
    valid = np.zeros(shape, dtype=bool)
    valid[..., 0] = True
    rows = np.zeros((N_RX, N_TX, K_OBSERVATIONS, N_PORT), dtype=np.complex128)
    rows[..., 0, :] = np.asarray(channel_rows, dtype=np.complex128)
    dummy = target_frame - source_frame  # only used for the clock assertion
    if dummy < 0:
        raise ValueError("a CSI snapshot cannot come from the future")
    return Window(
        map_id=view.map_id, route=view.route, target_frame=target_frame,
        decision_frame=source_frame, samples=samples, rows=rows, valid=valid,
        period=np.array(view.period, dtype=np.int64),
        delay=np.array(view.delay, dtype=np.int64),
        pilot_variance=np.array(view.pilot_variance, dtype=np.float64),
        weights=np.array(view.weights, dtype=np.float64), noise_w=float(view.noise_w),
    )


# ---------------------------------------------------------------------------
# Panel bookkeeping and aggregation.
# ---------------------------------------------------------------------------
def panel(expected_lead=None):
    """The 512 shared opportunities as ``(map, route, f)`` triples, in a fixed order."""
    triples = []
    for map_id, route, path in dev_routes():
        for f in SEND_FRAMES:
            triples.append((map_id, route, int(f), path))
    if len(triples) != 512:
        raise AssertionError(f"expected 512 opportunities, got {len(triples)}")
    if expected_lead is None:
        return triples
    for _, _, f, _ in triples:
        _ = int(f) - int(expected_lead)
    return triples


def aggregate(triples, wsr, method, lead=None, extra=None):
    """Route mean first, then equal-weight map mean.

    ``triples`` are ``(map, route, f, path)`` and ``wsr`` the aligned per-frame
    real WSR. Returns a JSON-ready dict with the per-frame arrays kept by the
    caller.
    """
    triples = list(triples)
    wsr = np.asarray(wsr, dtype=np.float64)
    if len(triples) != len(wsr):
        raise ValueError("triples and wsr must align")
    by_route = {}
    for (map_id, route, _f, _p), value in zip(triples, wsr):
        by_route.setdefault((int(map_id), int(route)), []).append(float(value))
    route_means = {f"{m}-{r}": float(np.mean(v)) for (m, r), v in by_route.items()}
    by_map = {}
    for key, value in route_means.items():
        map_id = int(key.split("-")[0])
        by_map.setdefault(map_id, []).append(value)
    map_means = {str(m): float(np.mean(v)) for m, v in sorted(by_map.items())}
    summary = dict(
        method=method,
        evaluation="horizon_development_diagnostic",
        delivery="assumed_on_time",
        lead_frames=None if lead is None else int(lead),
        lead_ms=None if lead is None else int(FRAME_MS * lead),
        frames=int(len(wsr)),
        routes=len(route_means),
        maps=len(map_means),
        mean_wsr_bit_s_hz=float(np.mean(list(map_means.values()))),
        route_wsr=route_means,
        map_wsr=map_means,
    )
    if extra:
        summary.update(extra)
    return summary


def assert_beam(beam, tag=""):
    """Per-frame complex beam contract: shape [8, 4], per-Tx power 1e-4 W."""
    beam = np.asarray(beam)
    if beam.shape != (N_TX, N_PORT) or not np.iscomplexobj(beam):
        raise ValueError(f"{tag}: bad beam {beam.shape} {beam.dtype}")
    power = (np.abs(beam) ** 2).sum(-1)
    np.testing.assert_allclose(power, TX_POWER, rtol=3e-5, atol=1e-10,
                               err_msg=f"{tag}: per-Tx power")
    return beam


def score_frames(channel, beams, weights, noise_w):
    """Physical WSR per frame; channel ``[F, 8, 8, 4]``, beams ``[F, 8, 4]``."""
    channel = np.asarray(channel, dtype=np.complex128)
    beams = np.asarray(beams, dtype=np.complex128)
    if channel.shape != (len(beams), N_RX, N_TX, N_PORT):
        raise ValueError(f"bad channel {channel.shape} for {len(beams)} beams")
    for i in range(len(beams)):
        assert_beam(beams[i], f"frame {i}")
    _rates, wsr, _power = score_physical(channel, beams, np.asarray(weights, dtype=np.float64),
                                         float(noise_w))
    return np.asarray(wsr, dtype=np.float64)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path
