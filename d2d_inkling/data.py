"""Whitelisted route adapter and causal per-frame pilot event features.

``RouteTrajectory`` is a lazy view of ONE route npz. Everything the policy may
read comes from ``ALLOWED_INPUT_KEYS`` only; the true channel ``h`` is reachable
solely through the label-only accessors ``true_channel``/``frame_label`` and
never enters ``frame_input``. Per decision frame ``d`` each link's delivered
pilot observations are packed into ``K_EVENTS`` newest-first event slots per
``schema.py``:

  * ``usable_samples(r, j, d)`` lists the sample frames ``s`` with ``s >= 0``,
    ``s % period[r, j] == 0`` and ``s + delay[r, j] <= d``; a pilot is a FRESH
    noisy observation at every frame and may only be read when delivered.
  * event slot ``t`` holds the (t+1)-th most recent usable observation (slot 0
    is the newest); slots beyond the usable history are all-zero and invalid.
  * ``has_prev[t]`` is True iff an older usable observation exists for that
    event's sample; with a full four-slot window that is exactly 'a 5th older
    usable sample exists' for the oldest slot, so the 5th most recent sample
    is fetched (window of up to five) to compute its diff features.
  * every real observation enters at most one event slot (no duplication);
    the 5th most recent sample only supplies the oldest slot's diffs.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import data_path
from .canonical import apply_order, compute_canonical_order
from .schema import (AGE, D_SHAPE, D_STRENGTH, EPS, EVENT_FEATURE_DIM, HAS_PREV,
                     INTERVAL, K_EVENTS, LOG_VAR, N_PORT, N_RX, N_TX, SHAPE,
                     SHAPE_DIM, STRENGTH, TX_POWER, VALID, FrameInput, FrameLabel)

ALLOWED_INPUT_KEYS = ("pilot_obs", "time", "period", "delay", "pilot_variance",
                      "weights", "noise_w")

_UPPER_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@dataclass
class RawFrame:
    """Event features of one decision frame in ORIGINAL index order."""

    events: np.ndarray      # float32 [8, 8, K, 39]
    valid: np.ndarray       # bool [8, 8, K], slot holds a delivered observation
    has_prev: np.ndarray    # bool [8, 8, K], older usable observation exists
    observed: np.ndarray    # bool [8, 8], link has >= 1 usable observation
    weights: np.ndarray     # float32 [8] rate weights in original order


class RouteTrajectory:
    """Whitelisted lazy view of one route npz.

    Policy inputs are exposed only for the ``ALLOWED_INPUT_KEYS``; all cached
    arrays are marked read-only. ``map_id``/``route`` are for splitting and
    logging only and never reach ``FrameInput``. The true channel is a
    label-only accessor.
    """

    def __init__(self, path: str | Path):
        self._path = data_path(path)
        self._npz = None
        self._frames: int | None = None
        self._cache: dict = {}

    # ------------------------------------------------------------------
    # Lazy archive handling.
    # ------------------------------------------------------------------
    def _archive(self):
        if self._npz is None:
            npz = np.load(self._path, allow_pickle=False)
            missing = [key for key in ALLOWED_INPUT_KEYS + ("h",) if key not in npz.files]
            if missing:
                npz.close()
                raise ValueError(f"Route {self._path.name} lacks keys {missing}")
            self._npz = npz
        return self._npz

    def _array(self, key: str) -> np.ndarray:
        if key not in self._cache:
            value = np.array(self._archive()[key])
            self._validate_key(key, value)
            value.setflags(write=False)
            self._cache[key] = value
        return self._cache[key]

    def _note_frames(self, frames: int) -> None:
        if self._frames is None:
            self._frames = int(frames)
        elif self._frames != frames:
            raise ValueError(f"Route {self._path.name}: inconsistent frame axis")

    def _validate_key(self, key: str, value: np.ndarray) -> None:
        name = self._path.name
        if key in ("pilot_obs", "h"):
            if value.shape[1:] != (N_RX, N_TX, N_PORT) or not np.iscomplexobj(value):
                raise ValueError(f"{name}: bad {key} {value.shape} {value.dtype}")
            self._note_frames(value.shape[0])
        elif key == "time":
            if value.ndim != 1 or not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"{name}: bad time {value.shape} {value.dtype}")
            self._note_frames(value.shape[0])
        elif key == "pilot_variance":
            if value.shape != (N_RX, N_TX) or not np.isfinite(value).all() or (value <= 0).any():
                raise ValueError(f"{name}: bad pilot_variance {value.shape}")
        elif key == "delay":
            if value.shape != (N_RX, N_TX) or not np.issubdtype(value.dtype, np.integer) or (value < 0).any():
                raise ValueError(f"{name}: bad delay {value.shape} {value.dtype}")
        elif key == "period":
            if value.shape != (N_RX, N_TX) or not np.issubdtype(value.dtype, np.integer) or (value < 1).any():
                raise ValueError(f"{name}: bad period {value.shape} {value.dtype}")
        elif key == "weights":
            if value.shape != (N_RX,) or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"{name}: bad weights {value.shape}")
        elif key == "noise_w":
            if value.size != 1 or not np.isfinite(value).all() or float(value.reshape(-1)[0]) <= 0:
                raise ValueError(f"{name}: bad noise_w {value.shape}")
        elif key in ("map_id", "route"):
            if value.size != 1 or not np.issubdtype(value.dtype, np.integer):
                raise ValueError(f"{name}: bad {key} {value.shape} {value.dtype}")

    def close(self) -> None:
        """Close the underlying NpzFile (cached arrays stay available)."""
        if self._npz is not None:
            self._npz.close()
            self._npz = None

    def __enter__(self) -> "RouteTrajectory":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------
    # Read-only whitelisted properties.
    # ------------------------------------------------------------------
    @property
    def path(self) -> Path:
        return self._path

    @property
    def pilot_obs(self) -> np.ndarray:
        """Fresh noisy per-frame pilot observations, complex64 [T, 8, 8, 4]."""
        return self._array("pilot_obs")

    @property
    def time(self) -> np.ndarray:
        return self._array("time")

    @property
    def pilot_variance(self) -> np.ndarray:
        return self._array("pilot_variance")

    @property
    def delay(self) -> np.ndarray:
        return self._array("delay")

    @property
    def period(self) -> np.ndarray:
        return self._array("period")

    @property
    def weights(self) -> np.ndarray:
        return self._array("weights")

    @property
    def noise_w(self) -> float:
        return float(self._array("noise_w").reshape(-1)[0])

    @property
    def n_frames(self) -> int:
        return int(self._array("time").shape[0])

    @property
    def map_id(self) -> int:
        """Logging/splitting only; never a policy input."""
        return int(self._array("map_id").reshape(-1)[0])

    @property
    def route(self) -> int:
        """Logging/splitting only; never a policy input."""
        return int(self._array("route").reshape(-1)[0])

    # ------------------------------------------------------------------
    # Label-only accessors.
    # ------------------------------------------------------------------
    @property
    def true_channel(self) -> np.ndarray:
        """True channel h, complex64 [T, 8, 8, 4] — labels and scoring ONLY."""
        return self._array("h")

    def frame_label(self, f: int) -> FrameLabel:
        """Ground truth for send frame f, in ORIGINAL index order (label only)."""
        if not 0 <= int(f) < self.n_frames:
            raise ValueError(f"send frame {f} outside route with {self.n_frames} frames")
        return FrameLabel(h=np.array(self.true_channel[int(f)]), noise_w=self.noise_w,
                          weights=np.array(self.weights))

    # ------------------------------------------------------------------
    # Causal sampling clock.
    # ------------------------------------------------------------------
    def _check_link(self, r: int, j: int) -> None:
        if not 0 <= int(r) < N_RX or not 0 <= int(j) < N_TX:
            raise ValueError(f"link ({r}, {j}) outside {N_RX}x{N_TX} grid")

    def _check_frame(self, d: int) -> None:
        if not 0 <= int(d) < self.n_frames:
            raise ValueError(f"decision frame {d} outside route with {self.n_frames} frames")

    def usable_samples(self, r: int, j: int, d: int) -> list[int]:
        """Ascending sample frames usable for link (r, j) at decision frame d.

        A pilot sampled at s may be read only when s >= 0, s % period[r, j]
        == 0 and s + delay[r, j] <= d; anything else would leak unsampled
        CSI. Matches evaluation.py's latest-pilot clock
        ``((f - 1 - delay) // period) * period`` with f = d + 1.
        """
        self._check_link(r, j)
        self._check_frame(d)
        period = int(self.period[int(r), int(j)])
        delay = int(self.delay[int(r), int(j)])
        latest = int(d) - delay
        return list(range(0, latest + 1, period)) if latest >= 0 else []

    # ------------------------------------------------------------------
    # Per-frame features.
    # ------------------------------------------------------------------
    def raw_frame_features(self, d: int, k_events: int = K_EVENTS,
                           strict_window: bool = False) -> RawFrame:
        """Raw event features of decision frame d in ORIGINAL index order.

        ``k_events`` selects the newest-first window size (dev ablations use
        K = 1/4/8); one extra older usable sample is fetched so the oldest
        slot's diff features and ``has_prev`` are exact. With
        ``strict_window=True`` the extra observation is NOT read: the window is
        exactly the ``k_events`` newest delivered observations, so the oldest
        slot has no diff features and ``has_prev == False``. The strict mode
        feeds the controlled four-observation experiment, where no information
        beyond the four observations of the physical teacher may reach the
        tokenizer, the canonical ordering or the features.
        """
        self._check_frame(d)
        k = int(k_events)
        if k < 1:
            raise ValueError(f"k_events must be >= 1, got {k}")
        pilot = self.pilot_obs.astype(np.complex128)
        variance = self.pilot_variance
        scale = np.sqrt(TX_POWER / self.noise_w)
        events = np.zeros((N_RX, N_TX, k, EVENT_FEATURE_DIM), np.float32)
        valid = np.zeros((N_RX, N_TX, k), bool)
        has_prev = np.zeros((N_RX, N_TX, k), bool)
        observed = np.zeros((N_RX, N_TX), bool)
        for r in range(N_RX):
            for j in range(N_TX):
                usable = self.usable_samples(r, j, d)
                if not usable:
                    continue
                observed[r, j] = True
                window = usable[-k:] if strict_window else usable[-(k + 1):]
                y = pilot[window, r, j] * scale
                gram = np.conj(y)[:, :, None] * y[:, None, :]
                trace = np.real(np.trace(gram, axis1=1, axis2=2))
                denom = trace + EPS
                shape = np.empty((len(window), SHAPE_DIM), np.float64)
                shape[:, :4] = np.diagonal(gram, axis1=1, axis2=2).real / denom[:, None]
                for pair, (a, b) in enumerate(_UPPER_PAIRS):
                    shape[:, 4 + 2 * pair] = gram[:, a, b].real / denom
                    shape[:, 5 + 2 * pair] = gram[:, a, b].imag / denom
                strength = np.log(denom)
                log_var = float(np.log(variance[r, j]))
                for t in range(min(len(usable), k)):
                    new = len(window) - 1 - t
                    prev = new - 1
                    row = np.zeros(EVENT_FEATURE_DIM, np.float64)
                    row[SHAPE] = shape[new]
                    row[STRENGTH] = strength[new]
                    if prev >= 0:
                        row[D_SHAPE] = shape[new] - shape[prev]
                        row[D_STRENGTH] = strength[new] - strength[prev]
                        row[INTERVAL] = window[new] - window[prev]
                        row[HAS_PREV] = 1.0
                    row[AGE] = (d + 1) - window[new]
                    row[LOG_VAR] = log_var
                    row[VALID] = 1.0
                    valid[r, j, t] = True
                    has_prev[r, j, t] = prev >= 0
                    events[r, j, t] = row
        return RawFrame(events=events, valid=valid, has_prev=has_prev,
                        observed=observed, weights=np.array(self.weights))

    def frame_input(self, d: int, k_events: int = K_EVENTS,
                    strict_window: bool = False) -> FrameInput:
        """Policy input of decision frame d: raw features in canonical order."""
        raw = self.raw_frame_features(d, k_events, strict_window=strict_window)
        order, swap_groups = compute_canonical_order(raw.weights, raw.events, raw.valid,
                                                    raw.has_prev, raw.observed)
        events, valid, has_prev, observed, weights = apply_order(
            raw.events, raw.valid, raw.has_prev, raw.observed, raw.weights, order)
        return FrameInput(events=events, valid=valid, has_prev=has_prev,
                          observed=observed, weights=weights, order=order,
                          swap_groups=swap_groups)
