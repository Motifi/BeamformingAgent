"""Causal LMMSE channel predictor for the CSI-age WMMSE comparison (group 2).

Fitted on TRAIN maps only (``panel.train_routes()``) and applied causally:
:func:`predict` receives a :class:`d2d_horizon.panel.Window` - the strict newest
four delivered observations per link at the information cutoff - and nothing
else. The true channel ``h`` is touched only by
:func:`estimate_temporal_envelope` / :func:`estimate_temporal_correlation`
(training-time statistics of the channel process) and by
:func:`panel_prediction_error` (offline error metric, after every prediction of
a route has been produced).

Conventions (row-channel, identical to ``d2d_horizon.panel`` and
``d2d_beamforming``):

  * a link ``(r, j)`` has a complex *row* channel ``g = h * sqrt(TX_POWER/noise_w)``
    whose four entries index the Tx ports; ``h`` lives in raw ``pilot_obs`` units
    with axis order ``[frame, Rx, Tx, port]``;
  * the spatial covariance is ``C_l = E[conj(g_a) g_b]`` (entries of ``E[g^H g]``),
    exactly the convention ``d2d_beamforming._wmmse_ops.SampleMatrices`` builds
    from ``conj(h_a) h_b`` and the one ``solve_frame`` consumes;
  * the temporal kernel is ``rho_l(m) = E[<g(s), g(s+m)>] / tr(C_l)`` with
    ``<u, v> = u^H v``, i.e. ``E[conj(g_a(s)) g_b(s+m)] = rho_l(m) C_l[a,b]``,
    ``rho_l(-m) = conj(rho_l(m))`` and ``rho_l(0) = 1``.

TWO-STAGE TEMPORAL MODEL (per-link phase, primary variant). A single global
complex kernel is not a credible model of this channel: the pooled complex
correlation is ``rho_hat(1) = 0.22`` while the per-link magnitude is
``mean|rho_l(1)| = 0.94``, because every link has its own Doppler carrier
``theta_l`` that cancels in the global average. The predictor therefore uses

    rho_l(m) = r(m) * exp(j * theta_l * m),

with ``r(m) = sum_c w_c b_c^m`` a phase-free real PSD envelope fitted on TRAIN
truth from ``E|tr(g(s)^H g(s+m))| / E(||g(s)|| ||g(s+m)||)``, and ``theta_l``
estimated causally from the delivered window (angle of the summed consecutive
observation-pair lag products divided by the mean frame gap, clamped to
``[-pi, pi]``). Both factors keep the kernel PSD: a sum of geometric sequences
with real ``b_c in (0,1)`` and weights ``w_c >= 0`` is a valid correlation
sequence, and multiplying by a unit-modulus carrier preserves that.

The global-kernel variant from the original spec is kept as a reported ablation
(:func:`fit_predictor` fits both; ``variant`` selects one).

LINEAR ESTIMATOR. The row convention is a genuine covariance notion
(``E[x^H y]`` is a Hermitian form), so with
``Psi[(i,a),(j,b)] = E[conj(Y_i,a) Y_j,b]`` and
``Phi[a,(j,b)] = E[conj(g_a(f)) Y_j,b]`` the complex Wiener filter is

    mean = E[g y^H] E[y y^H]^-1 y = conj(Phi Psi^-1 conj(y)),
    Sigma = C_l - Phi Psi^-1 Phi^H,

because ``E[g y^H] = conj(Phi)`` and ``E[y y^H] = conj(Psi)`` and ``conj(Psi)``
is *not* ``Psi`` (the two conventions are transposes of each other). ``Sigma`` is
returned in the row convention ``Sigma_ab = E[conj(dg_a) dg_b]``, i.e. exactly
the ``covariance`` argument of ``d2d_beamforming.wmmse.solve_frame``.
:func:`convention_report` proves every one of these statements numerically
against a synthetic process with known statistics and against
``d2d_beamforming._wmmse_ops.posterior``; ``tests/test_horizon_wmmse.py``
asserts the report's pass flags.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from d2d_beamforming.metrics import TX_POWER

from .panel import (
    K_OBSERVATIONS,
    LEADS,
    N_PORT,
    N_RX,
    N_TX,
    SEND_FRAMES,
    RouteView,
    Window,
    load_truth,
    observation_window,
    train_routes,
)

MAX_LAG = 32
FIT_ROUTES = 48
SELECT_ROUTES = 16
SHRINKS = (0.0, 0.5, 1.0)
VARIANTS = ("per-link-phase", "global-kernel")
PREDICTOR_VERSION = "row-carrier-mixture-v2"
_EYE = np.eye(N_PORT)
_PSD_TOLERANCE = 1e-8


# ---------------------------------------------------------------------------
# Temporal models
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TemporalEnvelope:
    """Phase-free real PSD envelope ``r(m) = sum_c w_c b_c^m``, ``b_c in (0,1)``."""

    weights: tuple
    decays: tuple

    def __post_init__(self):
        if not (len(self.weights) == len(self.decays) and self.weights):
            raise ValueError("envelope needs matching non-empty weights and decays")
        if any(not np.isfinite(value) for value in self.weights + self.decays):
            raise ValueError("envelope parameters must be finite")
        if any(weight < 0.0 for weight in self.weights):
            raise ValueError("envelope weights must be nonnegative")
        if abs(sum(self.weights) - 1.0) > 1e-12:
            raise ValueError("envelope weights must sum to one")
        if any(not 0.0 < decay < 1.0 for decay in self.decays):
            raise ValueError("envelope decays must lie in (0, 1)")

    @property
    def components(self) -> int:
        return len(self.weights)

    def value(self, lags):
        lag = np.abs(np.asarray(lags, dtype=np.float64))
        out = np.zeros(lag.shape, np.float64)
        for weight, decay in zip(self.weights, self.decays):
            out = out + weight * np.power(decay, lag)
        return out

    def coherence_frames(self) -> float:
        """Area under the envelope: effective memory in frames."""
        return float(sum(weight * decay / (1.0 - decay)
                         for weight, decay in zip(self.weights, self.decays)))

    def to_dict(self) -> dict:
        return {
            "form": "r(m) = sum_c w_c b_c^m (real, PSD by construction)",
            "components": self.components,
            "weights": [float(value) for value in self.weights],
            "decays_per_frame": [float(value) for value in self.decays],
            "coherence_frames": self.coherence_frames(),
            "r_1_to_16": [float(self.value(m)) for m in range(1, 17)],
        }

    @classmethod
    def from_dict(cls, payload) -> "TemporalEnvelope":
        return cls(tuple(float(v) for v in payload["weights"]),
                   tuple(float(v) for v in payload["decays_per_frame"]))


@dataclass(frozen=True, eq=False)
class TemporalKernel:
    """Global complex kernel ``rho(m) = sum_c w_c a_c^m``, ``a_c = b_c exp(j p_c)``."""

    weights: tuple
    rates: tuple
    phases: tuple

    def __post_init__(self):
        if not (len(self.weights) == len(self.rates) == len(self.phases)) or not self.weights:
            raise ValueError("kernel component arrays must be non-empty and equal length")
        if any(not np.isfinite(value) for value in self.weights + self.rates + self.phases):
            raise ValueError("kernel parameters must be finite")
        if any(weight < 0.0 for weight in self.weights):
            raise ValueError("kernel weights must be nonnegative")
        if abs(sum(self.weights) - 1.0) > 1e-12:
            raise ValueError("kernel weights must sum to one")
        if any(not 0.0 < rate < 1.0 for rate in self.rates):
            raise ValueError("kernel radii must lie in (0, 1)")

    @property
    def components(self) -> int:
        return len(self.weights)

    def rho(self, lags):
        lag = np.asarray(lags, dtype=np.float64)
        magnitude = np.abs(lag)
        value = np.zeros(lag.shape, np.complex128)
        for weight, rate, phase in zip(self.weights, self.rates, self.phases):
            value = value + weight * np.power(rate * np.exp(1j * phase), magnitude)
        return np.where(lag < 0.0, np.conjugate(value), value)

    def to_dict(self) -> dict:
        return {
            "form": "rho(m) = sum_c w_c a_c^m, a_c = r_c exp(j theta_c)",
            "components": self.components,
            "weights": [float(value) for value in self.weights],
            "radii": [float(value) for value in self.rates],
            "phases_rad": [float(value) for value in self.phases],
            "rho_1_to_8": [[float(self.rho(m).real), float(self.rho(m).imag)]
                           for m in range(1, 9)],
        }

    @classmethod
    def from_dict(cls, payload) -> "TemporalKernel":
        return cls(tuple(float(v) for v in payload["weights"]),
                   tuple(float(v) for v in payload["radii"]),
                   tuple(float(v) for v in payload["phases_rad"]))


# ---------------------------------------------------------------------------
# Fitting on TRAIN truth (training-time statistics only)
# ---------------------------------------------------------------------------
def select_train_routes(count=FIT_ROUTES):
    routes = train_routes()
    if count >= len(routes):
        return list(routes)
    index = np.unique(np.round(np.linspace(0, len(routes) - 1, count)).astype(int))
    return [routes[i] for i in index]


def residual_train_routes(excluded, count=SELECT_ROUTES):
    """Deterministic TRAIN subset disjoint from ``excluded`` (model selection only)."""
    blocked = {(int(m), int(r)) for m, r, _ in excluded}
    routes = [entry for entry in train_routes() if (int(entry[0]), int(entry[1])) not in blocked]
    if count >= len(routes):
        return routes
    index = np.unique(np.round(np.linspace(0, len(routes) - 1, count)).astype(int))
    return [routes[i] for i in index]


def estimate_temporal_envelope(entries, max_lag=MAX_LAG):
    """``r_hat(m) = E|tr(g(s)^H g(s+m))| / E(||g(s)|| ||g(s+m)||)`` on TRAIN truth."""
    numerator = np.zeros(max_lag + 1)
    denominator = np.zeros(max_lag + 1)
    for _map_id, _route, path in entries:
        h = load_truth(path)
        energy = np.einsum("s...a,s...a->s...", h.conj(), h).real
        alive = energy.mean(0) > 0.0
        for lag in range(1, max_lag + 1):
            products = np.einsum("s...a,s...a->s...", h[:-lag].conj(), h[lag:])
            numerator[lag] += float(np.abs(products)[:, alive].sum())
            denominator[lag] += float(np.sqrt(energy[:-lag] * energy[lag:])[:, alive].sum())
    envelope = np.ones(max_lag + 1)
    envelope[1:] = numerator[1:] / np.maximum(denominator[1:], 1e-300)
    return envelope


def estimate_temporal_correlation(entries, max_lag=MAX_LAG):
    """Pooled complex ``rho_hat(m)`` and the mean per-link ``|rho_l(m)|`` on TRAIN truth."""
    total = np.zeros(max_lag + 1, np.complex128)
    weight = np.zeros(max_lag + 1)
    magnitude = np.zeros(max_lag + 1)
    magnitude_weight = np.zeros(max_lag + 1)
    for _map_id, _route, path in entries:
        h = load_truth(path)
        frames = h.shape[0]
        energy = np.einsum("s...a,s...a->...", h.conj(), h).real / frames
        alive = energy > 0.0
        if not bool(alive.any()):
            continue
        denominator = np.where(alive, energy, 1.0)
        for lag in range(1, max_lag + 1):
            inner = np.einsum("s...a,s...a->...", h[:-lag].conj(), h[lag:])
            per_link = inner / denominator / (frames - lag)
            mask = np.broadcast_to(alive, per_link.shape)
            total[lag] += per_link[mask].sum()
            weight[lag] += float(mask.sum())
            magnitude[lag] += float(np.abs(per_link[alive]).sum())
            magnitude_weight[lag] += float(alive.sum())
    correlation = np.ones(max_lag + 1, np.complex128)
    correlation[1:] = total[1:] / np.maximum(weight[1:], 1.0)
    absolute = np.ones(max_lag + 1)
    absolute[1:] = magnitude[1:] / np.maximum(magnitude_weight[1:], 1.0)
    return correlation, absolute


def _fit_geometric(target, components, real_only):
    """Deterministic grid search plus local refinement of sum_c w_c a_c^m."""
    from scipy.optimize import least_squares

    target = np.asarray(target, dtype=np.complex128)
    lags = np.arange(1, len(target) + 1, dtype=np.float64)
    grows = np.geomspace(0.05, 0.995, 26)
    angles = np.zeros(1) if real_only else np.linspace(-np.pi, np.pi, 49, endpoint=False)
    weights = np.array([0.25, 0.5, 0.75])

    def expand(parameters):
        if components == 1:
            grow = np.array([parameters[0]])
            angle = np.array([0.0 if real_only else parameters[1]])
            weight = np.array([1.0])
        elif real_only:
            grow = np.array([parameters[0], parameters[1]])
            angle = np.zeros(2)
            weight = np.array([parameters[2], 1.0 - parameters[2]])
        else:
            grow = np.array([parameters[0], parameters[2]])
            angle = np.array([parameters[1], parameters[3]])
            weight = np.array([parameters[4], 1.0 - parameters[4]])
        return grow, angle, weight

    def model(parameters):
        grow, angle, weight = expand(parameters)
        return np.sum(weight[:, None]
                      * (grow[:, None] * np.exp(1j * angle[:, None])) ** lags[None], axis=0)

    def residual(parameters):
        difference = model(parameters) - target
        return np.concatenate([difference.real, difference.imag])

    starts = []
    if components == 1:
        if real_only:
            grid = grows.reshape(-1, 1) ** lags.reshape(1, -1)              # (G, M)
        else:
            base = (grows[:, None] * np.exp(1j * angles[None, :]))          # (G, A)
            grid = base[:, :, None] ** lags.reshape(1, 1, -1)               # (G, A, M)
        cost = (np.abs(grid - target) ** 2).sum(-1)
        for index in np.argsort(cost.ravel(), kind="stable")[:4]:
            position = np.unravel_index(index, cost.shape)
            if real_only:
                starts.append([float(grows[position[0]])])
            else:
                starts.append([float(grows[position[0]]), float(angles[position[1]])])
        lower, upper = ([1e-4], [0.9999]) if real_only else (
            [1e-4, -np.pi], [0.9999, np.pi])
    else:
        half = weights.reshape((1, 1, -1, 1) if real_only else (1, 1, 1, 1, -1, 1))
        if real_only:
            first = grows.reshape(-1, 1, 1, 1) ** lags.reshape(1, 1, 1, -1)      # (G,1,1,M)
            second = grows.reshape(1, -1, 1, 1) ** lags.reshape(1, 1, 1, -1)     # (1,G,1,M)
        else:
            base = (grows[:, None] * np.exp(1j * angles[None, :]))               # (G, A)
            first = base.reshape(base.shape[0], base.shape[1], 1, 1, 1, 1) ** lags.reshape(1, 1, 1, 1, 1, -1)
            second = base.reshape(1, 1, base.shape[0], base.shape[1], 1, 1) ** lags.reshape(1, 1, 1, 1, 1, -1)
        grid = half * first + (1.0 - half) * second
        cost = (np.abs(grid - target) ** 2).sum(-1)
        for index in np.argsort(cost.ravel(), kind="stable")[:6]:
            position = np.unravel_index(index, cost.shape)
            first_grow = float(grows[position[0]])
            second_grow = float(grows[position[1]] if real_only else grows[position[2]])
            weight = float(weights[position[-1]])
            if first_grow > second_grow:
                first_grow, second_grow = second_grow, first_grow
                weight = 1.0 - weight
            if real_only:
                starts.append([first_grow, second_grow, weight])
            else:
                starts.append([first_grow, float(angles[position[1]]),
                               second_grow, float(angles[position[3]]), weight])
        if real_only:
            lower, upper = [1e-4, 1e-4, 1e-4], [0.9999, 0.9999, 1.0 - 1e-4]
        else:
            lower = [1e-4, -np.pi, 1e-4, -np.pi, 1e-4]
            upper = [0.9999, np.pi, 0.9999, np.pi, 1.0 - 1e-4]
    best = None
    for start in starts:
        solution = least_squares(residual, np.asarray(start, dtype=np.float64),
                                 bounds=(lower, upper), method="trf",
                                 xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=4000)
        cost_value = float(np.sum(residual(solution.x) ** 2))
        if best is None or cost_value < best[1] - 1e-15:
            best = (solution.x, cost_value)
    grow, angle, weight = expand(best[0])
    weight = weight / weight.sum()
    return grow, angle, weight, best[1]


def fit_envelope(envelope, components=2):
    """Fit the real PSD envelope (and report the stretched-exponential alternative)."""
    from scipy.optimize import least_squares

    target = np.asarray(envelope, dtype=np.float64)[1:]
    lags = np.arange(1, len(target) + 1, dtype=np.float64)
    grow, _angle, weight, cost = _fit_geometric(target, components, real_only=True)
    fitted = TemporalEnvelope(tuple(float(v) for v in weight), tuple(float(v) for v in grow))
    # Stretched exponential r(m) = exp(-(m/tau)^kappa), kappa in (0,1] is PSD
    # (Lévy-stable characteristic function); reported for comparison only.
    def residual(parameters):
        tau, kappa = parameters
        return np.exp(-np.power(lags / tau, kappa)) - target

    starts = [[float(tau), float(kappa)] for tau in (1.0, 3.0, 8.0, 20.0, 60.0)
              for kappa in (0.3, 0.5, 0.8, 1.0)]
    best = None
    for start in starts:
        solution = least_squares(residual, np.asarray(start), bounds=([1e-2, 1e-2], [1e4, 1.0]),
                                 method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        value = float(np.sum(residual(solution.x) ** 2))
        if best is None or value < best[1] - 1e-15:
            best = (solution.x, value)
    return fitted, {
        "envelope_hat_1_to_16": [float(value) for value in envelope[1:17]],
        "geometric_fit_cost": cost,
        "stretched_exponential": {"tau_frames": float(best[0][0]), "kappa": float(best[0][1]),
                                  "cost": best[1]},
    }


def fit_temporal_kernel(correlation, components):
    grow, angle, weight, cost = _fit_geometric(correlation, components, real_only=False)
    return TemporalKernel(tuple(float(v) for v in weight), tuple(float(v) for v in grow),
                          tuple(float(v) for v in angle)), cost


# ---------------------------------------------------------------------------
# Per-link carrier and temporal blocks
# ---------------------------------------------------------------------------
def link_carriers(window: Window) -> tuple:
    """Causal per-link Doppler carrier ``theta_l`` (rad/frame) from the window.

    ``theta_l = angle(sum_k sum_a conj(Y_{k+1,a}) Y_{k,a}) / gap`` with the pairs
    taken older->newer, so the phase is the one a forward prediction must apply;
    ``gap`` is the mean frame spacing of those pairs. Links with fewer than two
    observations get ``theta_l = 0``. The result is clamped to ``[-pi, pi]``.

    The delivered observations of a link are ``period`` frames apart, so only
    ``theta_l mod 2*pi/period`` is identifiable: :func:`carrier_candidates`
    enumerates the `period` aliasing-equivalent candidates and the predictor
    averages over them (uniform prior), which is the honest causal treatment.
    """
    rows = scaled_rows(window)
    samples = np.asarray(window.samples, dtype=np.int64)
    observations = rows.shape[2]
    if observations < 2:
        return np.zeros((N_RX, N_TX)), {"pairs": 0, "mean_gap": float("nan")}
    products = np.einsum("...ka,...ka->...k", np.conj(rows[..., 1:, :]), rows[..., :-1, :])
    total = products.sum(-1)
    gaps = samples[..., :-1] - samples[..., 1:]                     # older spacing > 0
    gap = gaps.mean(-1)
    theta = np.angle(total) / np.maximum(gap, 1.0)
    theta = np.clip(theta, -np.pi, np.pi)
    return theta, {"pairs": int(observations - 1), "mean_gap": float(gap.mean())}


def carrier_candidates(window: Window) -> tuple:
    """Aliasing-equivalent carriers ``theta + 2*pi*n/period`` and their weights."""
    theta, info = link_carriers(window)
    period = np.asarray(window.period, dtype=np.int64)
    counts = max(int(period.max()), 1)
    candidates = theta[..., None] + (2.0 * np.pi / period[..., None]) * np.arange(counts)
    weights = np.zeros(theta.shape + (counts,))
    for index in range(counts):
        weights[..., index] = (period > index).astype(np.float64)
    weights = weights / weights.sum(-1, keepdims=True)
    return candidates, weights, {**info, "max_candidates": counts,
                                 "period_histogram": [int((period == p).sum())
                                                      for p in range(1, counts + 1)]}


def envelope_blocks(window: Window, envelope: TemporalEnvelope, theta: np.ndarray):
    """Row-convention temporal blocks ``R[i,j] = rho_l(s_j - s_i)`` and ``q_j``."""
    samples = np.asarray(window.samples, dtype=np.int64)
    lag = samples[..., None, :] - samples[..., :, None]             # [i,j] = s_j - s_i
    ahead = samples - int(window.target_frame)                      # s_k - f
    carrier = theta[..., None, None]
    temporal = envelope.value(lag) * np.exp(1j * carrier * lag)
    forward = envelope.value(ahead) * np.exp(1j * theta[..., None] * ahead)
    return temporal, forward


def kernel_blocks(window: Window, kernel: TemporalKernel):
    samples = np.asarray(window.samples, dtype=np.int64)
    lag = samples[..., None, :] - samples[..., :, None]
    ahead = samples - int(window.target_frame)
    temporal = kernel.rho(lag)
    forward = np.broadcast_to(kernel.rho(ahead), (N_RX, N_TX, samples.shape[-1])).copy()
    return temporal, forward


# ---------------------------------------------------------------------------
# Spatial prior from the delivered window
# ---------------------------------------------------------------------------
def scaled_rows(window: Window) -> np.ndarray:
    return window.rows * np.sqrt(TX_POWER / window.noise_w)


def spatial_prior(window: Window, shrink: float) -> np.ndarray:
    """Row-convention per-link spatial covariance estimated from the window rows.

    ``sample = (1/K) sum_k Y_k^H Y_k - v I`` with the delivered scaled rows and
    per-link scaled pilot noise variance ``v``; ``shrink`` blends the sample with
    its isotropic trace-matched version; the result is projected to PSD by
    eigenvalue clipping at ``1e-9 * trace``. A degenerate estimate falls back to
    the pilot-noise-floor isotropic prior instead of being inflated.
    """
    shrink = float(shrink)
    if not 0.0 <= shrink <= 1.0:
        raise ValueError(f"shrink must be in [0, 1], got {shrink}")
    rows = scaled_rows(window)
    variance = window.scaled_variance()
    observations = rows.shape[2]
    sample = np.einsum("...ka,...kb->...ab", rows.conj(), rows) / observations
    sample = sample - variance[..., None, None] * _EYE
    isotropic = np.trace(sample, axis1=-2, axis2=-1).real / N_PORT
    raw = shrink * sample + (1.0 - shrink) * isotropic[..., None, None] * _EYE
    raw = (raw + np.conj(np.swapaxes(raw, -1, -2))) * 0.5
    trace = np.trace(raw, axis1=-2, axis2=-1).real
    eigenvalues, vectors = np.linalg.eigh(raw)
    floor = np.maximum(1e-9 * trace, 1e-12 * variance)
    clipped = np.maximum(eigenvalues.real, floor[..., None])
    clipped = np.where(np.isfinite(clipped), clipped, np.maximum(variance, 0.0)[..., None])
    prior = (vectors * clipped[..., None, :]) @ np.conj(np.swapaxes(vectors, -1, -2))
    prior = (prior + np.conj(np.swapaxes(prior, -1, -2))) * 0.5
    degenerate = (~np.isfinite(trace)) | (trace <= 0.0) | (~np.isfinite(prior).all(axis=(-2, -1)))
    fallback = (np.maximum(variance, 0.0) / N_PORT)[..., None, None] * _EYE
    prior = np.where(degenerate[..., None, None], fallback, prior)
    if not np.isfinite(prior).all():
        raise ValueError("non-finite spatial prior")
    return prior


# ---------------------------------------------------------------------------
# Linear estimator
# ---------------------------------------------------------------------------
def row_covariance_report(covariance) -> dict:
    """Hermiticity / PSD / finiteness audit of a ``[..., 4, 4]`` row covariance."""
    covariance = np.asarray(covariance)
    hermitian_error = float(np.max(np.abs(covariance - np.conj(np.swapaxes(covariance, -1, -2)))))
    eigenvalues = np.linalg.eigvalsh((covariance + np.conj(np.swapaxes(covariance, -1, -2))) * 0.5)
    scale = np.maximum(np.abs(eigenvalues).max(axis=-1), 1.0)
    return {
        "hermitian_error": hermitian_error,
        "finite": bool(np.isfinite(covariance).all()),
        "min_eigenvalue": float(eigenvalues.min()),
        "min_relative_eigenvalue": float((eigenvalues.min(axis=-1) / scale).min()),
        "trace_median": float(np.median(np.trace(covariance, axis1=-2, axis2=-1).real)),
    }


def assert_row_covariance(covariance, tag=""):
    """Every covariance handed to ``solve_frame`` must be Hermitian PSD and finite."""
    report = row_covariance_report(covariance)
    if not report["finite"]:
        raise AssertionError(f"{tag}: non-finite covariance")
    if report["hermitian_error"] > 1e-9 * max(1.0, abs(report["trace_median"])):
        raise AssertionError(f"{tag}: covariance is not Hermitian ({report['hermitian_error']})")
    if report["min_relative_eigenvalue"] < -_PSD_TOLERANCE:
        raise AssertionError(f"{tag}: covariance is not PSD ({report['min_relative_eigenvalue']})")
    return report


def project_psd(error):
    """Clip an LMMSE error covariance to a strictly positive spectrum (numerics only)."""
    error = (np.asarray(error) + np.conj(np.swapaxes(error, -1, -2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(error)
    scale = np.maximum(np.abs(eigenvalues).max(axis=-1), 1.0)
    if float((eigenvalues.min(axis=-1) / scale).min()) < -_PSD_TOLERANCE:
        raise AssertionError("LMMSE error covariance lost positive semidefiniteness")
    clipped = np.maximum(eigenvalues.real, 1e-12 * scale[..., None])
    error = (vectors * clipped[..., None, :]) @ np.conj(np.swapaxes(vectors, -1, -2))
    return (error + np.conj(np.swapaxes(error, -1, -2))) * 0.5


def lmmse_core(prior, rows, variance, temporal, forward):
    """Exact row-convention LMMSE from precomputed temporal blocks.

    ``prior`` ``[8,8,4,4]``; ``rows`` ``[8,8,K,4]``; ``variance`` ``[8,8]`` (scaled
    pilot noise variance); ``temporal`` ``[8,8,K,K]`` with
    ``temporal[i,j] = rho(s_j - s_i)``; ``forward`` ``[8,8,K]`` with
    ``forward[k] = rho(s_k - f)``.
    """
    prior = np.asarray(prior, dtype=np.complex128)
    rows = np.asarray(rows, dtype=np.complex128)
    variance = np.asarray(variance, dtype=np.float64)
    temporal = np.asarray(temporal, dtype=np.complex128)
    forward = np.asarray(forward, dtype=np.complex128)
    observations = rows.shape[2]
    ports = prior.shape[-1]
    covariance = (temporal[..., :, None, :, None] * prior[..., None, :, None, :]).reshape(
        N_RX, N_TX, observations * ports, observations * ports)
    covariance = covariance + variance[..., None, None] * np.eye(observations * ports)
    cross = (forward[..., None, :, None] * prior[..., :, None, :]).reshape(
        N_RX, N_TX, ports, observations * ports)
    stacked = rows.reshape(N_RX, N_TX, observations * ports)
    # Right-hand sides: conj(y) and Phi^H (Psi = E[y^H y] is Hermitian).
    right = np.concatenate([np.conj(stacked)[..., None],
                            np.conj(np.swapaxes(cross, -1, -2))], axis=-1)
    solution = np.linalg.solve(covariance, right)
    mean = np.conj(np.einsum("...ab,...b->...a", cross, solution[..., 0]))
    error = prior - np.einsum("...ab,...bc->...ac", cross, solution[..., 1:])
    if not np.isfinite(mean).all():
        raise ValueError("non-finite predictive mean")
    return mean, error


# ---------------------------------------------------------------------------
# Predictor parameters and prediction
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PredictorParams:
    variant: str
    shrink: float
    envelope: TemporalEnvelope = None
    kernel: TemporalKernel = None
    inflation: float = 1.0
    mean_scale: dict = None

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown predictor variant {self.variant}")
        if self.variant == "per-link-phase" and self.envelope is None:
            raise ValueError("the per-link-phase variant needs an envelope")
        if self.variant == "global-kernel" and self.kernel is None:
            raise ValueError("the global-kernel variant needs a kernel")
        if not self.inflation > 0.0:
            raise ValueError("covariance inflation must be positive")

    def scale_for(self, lead) -> float:
        if not self.mean_scale:
            return 1.0
        return float(self.mean_scale.get(str(int(lead)), 1.0))

    def to_dict(self) -> dict:
        payload = {
            "variant": self.variant,
            "shrink": float(self.shrink),
            "covariance_inflation": float(self.inflation),
            "mean_scale": {str(key): float(value) for key, value in (self.mean_scale or {}).items()},
            "mean_scale_meaning": ("per-lead amplitude calibration gamma = Re<g,m>/<|m|^2> "
                                   "fitted on TRAIN; the mean is gamma*m and the row-convention "
                                   "covariance gains the (1-gamma)^2 conj(m_a) m_b floor"),
            "shrink_meaning": ("C_l = shrink*sample + (1-shrink)*(tr(sample)/4)*I; "
                               "shrink=0 is the isotropic prior"),
            "spatial_prior": ("row convention C_l = E[conj(g_a) g_b], "
                              "sample = (1/K) sum_k Y_k^H Y_k - v I, PSD eigen-clipped "
                              "at 1e-9 trace (pilot-noise isotropic fallback)"),
        }
        if self.envelope is not None:
            payload["envelope"] = self.envelope.to_dict()
        if self.kernel is not None:
            payload["temporal_kernel"] = self.kernel.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload) -> "PredictorParams":
        return cls(variant=payload["variant"], shrink=float(payload["shrink"]),
                   envelope=(TemporalEnvelope.from_dict(payload["envelope"])
                             if "envelope" in payload else None),
                   kernel=(TemporalKernel.from_dict(payload["temporal_kernel"])
                           if "temporal_kernel" in payload else None),
                   inflation=float(payload.get("covariance_inflation", 1.0)),
                   mean_scale=payload.get("mean_scale") or None)


@dataclass(frozen=True, eq=False)
class Prediction:
    """Row-channel posterior mean ``[8,8,4]``, error covariance ``[8,8,4,4]``."""

    mean: np.ndarray
    covariance: np.ndarray
    prior: np.ndarray
    raw_covariance: np.ndarray
    carriers: np.ndarray
    carrier_info: dict = None


def predict(window: Window, params: PredictorParams) -> Prediction:
    """Conditional LMMSE prediction of ``g(f)`` from the delivered window only.

    For the primary per-link-phase variant the posterior is the mixture over the
    aliasing-equivalent carriers of every link (uniform prior): the mixture mean
    is the weighted mean of the per-candidate LMMSE means and the mixture error
    covariance adds the between-candidate spread, so an unresolved carrier
    shrinks the prediction instead of rotating it arbitrarily.
    """
    if not bool(np.asarray(window.valid).all()):
        raise ValueError("the causal predictor expects every delivered slot to be valid")
    prior = spatial_prior(window, params.shrink)
    rows = scaled_rows(window)
    if params.variant == "per-link-phase":
        candidates, weights, info = carrier_candidates(window)
        carriers = candidates[..., 0]
        means, errors = [], []
        for index in range(candidates.shape[-1]):
            temporal, forward = envelope_blocks(window, params.envelope, candidates[..., index])
            component_mean, component_error = lmmse_core(
                prior, rows, window.scaled_variance(), temporal, forward)
            means.append(component_mean)
            errors.append(component_error)
        mean = np.einsum("...k,...ka->...a", weights, np.stack(means, axis=-2))
        covariance = np.zeros_like(errors[0])
        for index, (component_mean, component_error) in enumerate(zip(means, errors)):
            spread = component_mean - mean
            covariance = covariance + weights[..., index, None, None] * (
                component_error + np.einsum("...a,...b->...ab", np.conj(spread), spread))
        error = covariance
        carrier_info = info
    else:
        carriers = np.zeros((N_RX, N_TX))
        carrier_info = {}
        temporal, forward = kernel_blocks(window, params.kernel)
        mean, error = lmmse_core(prior, rows, window.scaled_variance(), temporal, forward)
    scale = params.scale_for(window.lead)
    if scale != 1.0:
        offset = (1.0 - scale) * mean
        error = error + np.einsum("...a,...b->...ab", np.conj(offset), offset)
        mean = scale * mean
    error = project_psd(error)
    inflated = params.inflation * error
    assert_row_covariance(inflated, "predict")
    return Prediction(mean=mean, covariance=inflated, prior=prior,
                      raw_covariance=error, carriers=carriers, carrier_info=carrier_info)


def predict_group2_window(view: RouteView, frame: int, lead: int,
                          params: PredictorParams) -> tuple:
    """Strict window plus prediction for one ``(route, frame, lead)`` opportunity."""
    window = observation_window(view, int(frame), int(lead), K_OBSERVATIONS)
    return window, predict(window, params)


# ---------------------------------------------------------------------------
# Offline error metric and calibration (truth read only here)
# ---------------------------------------------------------------------------
def panel_prediction_error(entries, params: PredictorParams, frames=SEND_FRAMES,
                          leads=LEADS) -> dict:
    """NMSE of the predictor on a panel, per lead and link class, plus calibration."""
    direct_mask = np.eye(N_RX, N_TX, dtype=bool)
    table = {}
    for lead in leads:
        table[int(lead)] = {key: {"error": 0.0, "signal": 0.0, "trace": 0.0, "links": 0,
                                  "inner": 0.0, "mean_energy": 0.0}
                            for key in ("pooled", "direct", "cross", "newest", "zero")}
    for _map_id, _route, path in entries:
        view = RouteView.load(path)
        scale = np.sqrt(TX_POWER / view.noise_w)
        windows = [observation_window(view, int(frame), int(lead), K_OBSERVATIONS)
                   for lead in leads for frame in frames]
        predictions = [predict(window, params) for window in windows]
        observed = [scaled_rows(window)[..., 0, :] for window in windows]
        truth = load_truth(path)                        # scoring only, after prediction
        for window, prediction, newest in zip(windows, predictions, observed):
            target = truth[window.target_frame] * scale
            error = target - prediction.mean
            bucket = table[int(window.lead)]
            for label, mask in (("pooled", np.ones_like(direct_mask)),
                                ("direct", direct_mask),
                                ("cross", ~direct_mask)):
                bucket[label]["error"] += float((np.abs(error[mask]) ** 2).sum())
                bucket[label]["signal"] += float((np.abs(target[mask]) ** 2).sum())
            # Closed-form optimal per-lead amplitude gamma = Re<g, m> / |m|^2.
            bucket["pooled"]["inner"] += float(
                np.real(np.einsum("...a,...a->...", np.conj(prediction.mean), target)).sum())
            bucket["pooled"]["mean_energy"] += float(
                (np.abs(prediction.mean) ** 2).sum())
            bucket["pooled"]["trace"] += float(
                np.trace(prediction.raw_covariance, axis1=-2, axis2=-1).real.sum())
            bucket["pooled"]["links"] += int(N_RX * N_TX)
            bucket["newest"]["error"] += float((np.abs(target - newest) ** 2).sum())
            bucket["newest"]["signal"] += float((np.abs(target) ** 2).sum())
            bucket["zero"]["error"] += float((np.abs(target) ** 2).sum())
            bucket["zero"]["signal"] += float((np.abs(target) ** 2).sum())
    output = {"variant": params.variant, "shrink": float(params.shrink),
              "routes": len(entries), "frames": len(frames),
              "send_frames": [int(frames[0]), int(frames[-1])], "leads": {},
              "calibration": {}}
    for lead in leads:
        row = {}
        for key, bucket in table[int(lead)].items():
            row[f"{key}_nmse"] = bucket["error"] / bucket["signal"]
        row["mean_plugin_trace"] = table[int(lead)]["pooled"]["trace"] / max(
            table[int(lead)]["pooled"]["links"], 1)
        row["mean_squared_error"] = table[int(lead)]["pooled"]["error"] / max(
            table[int(lead)]["pooled"]["links"], 1)
        row["inflation_ratio"] = (row["mean_squared_error"] / row["mean_plugin_trace"]
                                  if row["mean_plugin_trace"] > 0 else float("nan"))
        inner = table[int(lead)]["pooled"]["inner"]
        energy = table[int(lead)]["pooled"]["mean_energy"]
        signal = table[int(lead)]["pooled"]["signal"]
        row["optimal_mean_scale"] = float(np.clip(inner / energy, 0.0, 1.0)) if energy > 0 else 0.0
        row["nmse_at_optimal_mean_scale"] = float(
            (signal - inner * inner / energy) / signal if energy > 0 else 1.0)
        output["leads"][str(int(lead))] = row
    pooled = {}
    for key in ("pooled", "direct", "cross", "newest", "zero"):
        error = sum(table[int(lead)][key]["error"] for lead in leads)
        signal = sum(table[int(lead)][key]["signal"] for lead in leads)
        pooled[f"{key}_nmse"] = error / signal
    trace = sum(table[int(lead)]["pooled"]["trace"] for lead in leads)
    squared = sum(table[int(lead)]["pooled"]["error"] for lead in leads)
    pooled["mean_plugin_trace"] = trace / max(sum(table[int(lead)]["pooled"]["links"]
                                                  for lead in leads), 1)
    pooled["mean_squared_error"] = squared / max(sum(table[int(lead)]["pooled"]["links"]
                                                     for lead in leads), 1)
    pooled["inflation_ratio"] = (pooled["mean_squared_error"] / pooled["mean_plugin_trace"]
                                 if pooled["mean_plugin_trace"] > 0 else float("nan"))
    output["pooled"] = pooled
    output["calibration"] = {
        "rule": ("per-lead amplitude gamma from the closed-form optimum on TRAIN; one scalar "
                 "covariance inflation if the plug-in trace underestimates the error by >1.3x"),
        "pooled_inflation_ratio": pooled["inflation_ratio"],
        "applied_inflation": float(params.inflation),
        "applied_mean_scale": {str(key): float(value)
                               for key, value in (params.mean_scale or {}).items()},
    }
    return output


def fit_predictor(frames=SEND_FRAMES, leads=LEADS, verbose=False) -> tuple:
    """Fit both variants on TRAIN maps and pick ``shrink`` by TRAIN NMSE.

    Returns ``(per_link_params, global_params, selection)``. ``per-link-phase`` is
    the primary group-2 predictor; ``global-kernel`` is the reported ablation.
    """
    def log(message):
        if verbose:
            print(message, flush=True)

    fit_entries = select_train_routes(FIT_ROUTES)
    selection_entries = residual_train_routes(fit_entries, SELECT_ROUTES)
    log(f"fit: {len(fit_entries)} TRAIN routes for statistics, "
        f"{len(selection_entries)} disjoint TRAIN routes for selection")
    envelope_hat = estimate_temporal_envelope(fit_entries)
    correlation, absolute = estimate_temporal_correlation(fit_entries)
    envelope, envelope_fit = fit_envelope(envelope_hat, components=2)
    log(f"envelope {envelope.to_dict()['weights']} x {envelope.to_dict()['decays_per_frame']}")
    kernels = {}
    for components in (1, 2):
        kernels[components], cost = fit_temporal_kernel(correlation, components)
        log(f"global kernel C={components} cost={cost:.6g} "
            f"radii={kernels[components].rates} phases={kernels[components].phases}")
    candidates = []
    for shrink in SHRINKS:
        params = PredictorParams("per-link-phase", shrink, envelope=envelope)
        error = panel_prediction_error(selection_entries, params, frames, leads)
        candidates.append((error["pooled"]["pooled_nmse"], "per-link-phase", shrink, error))
        log(f"  per-link-phase shrink={shrink}: train NMSE "
            f"{error['pooled']['pooled_nmse']:.4f}")
    for components in (1, 2):
        for shrink in SHRINKS:
            params = PredictorParams("global-kernel", shrink, kernel=kernels[components])
            error = panel_prediction_error(selection_entries, params, frames, leads)
            candidates.append((error["pooled"]["pooled_nmse"], "global-kernel", shrink,
                               error, components))
            log(f"  global-kernel C={components} shrink={shrink}: train NMSE "
                f"{error['pooled']['pooled_nmse']:.4f}")
    primary = min((item for item in candidates if item[1] == "per-link-phase"),
                  key=lambda item: (item[0], item[2]))
    ablation = min((item for item in candidates if item[1] == "global-kernel"),
                   key=lambda item: (item[0], item[2], item[4]))
    # Per-lead amplitude calibration gamma = Re<g, m> / |m|^2 (closed form on TRAIN),
    # then one scalar covariance inflation on the calibrated posterior.
    mean_scale = {str(int(lead)): float(primary[3]["leads"][str(int(lead))]["optimal_mean_scale"])
                  for lead in leads}
    log(f"  per-lead mean scale {mean_scale}")
    calibrated = PredictorParams("per-link-phase", primary[2], envelope=envelope,
                                 mean_scale=mean_scale)
    calibrated_error = panel_prediction_error(selection_entries, calibrated, frames, leads)
    ratio = calibrated_error["pooled"]["inflation_ratio"]
    inflation = float(ratio) if ratio > 1.3 else 1.0
    log(f"  calibrated train NMSE {calibrated_error['pooled']['pooled_nmse']:.4f} "
        f"inflation {inflation:.3f}")
    per_link = PredictorParams("per-link-phase", primary[2], envelope=envelope,
                               inflation=inflation, mean_scale=mean_scale)
    global_params = PredictorParams("global-kernel", ablation[2],
                                    kernel=kernels[ablation[4]])
    selection = {
        "fit_routes": len(fit_entries),
        "selection_routes": len(selection_entries),
        "selection_rule": ("minimum TRAIN panel NMSE per variant over shrink in {0,0.5,1}"
                          " (and over C in {1,2} for the global-kernel ablation); the "
                          "per-lead amplitude scale and the scalar covariance inflation are "
                          "closed-form/1-D fits on the same disjoint TRAIN selection routes"),
        "envelope_fit": envelope_fit,
        "envelope_hat_lag_1_to_16": [float(value) for value in envelope_hat[1:17]],
        "rho_hat_global": [{"lag": int(lag), "real": float(correlation[lag].real),
                            "imag": float(correlation[lag].imag),
                            "abs": float(abs(correlation[lag])),
                            "per_link_abs_mean": float(absolute[lag])}
                           for lag in range(1, MAX_LAG + 1)],
        "global_kernel_candidates": {str(key): value.to_dict() for key, value in kernels.items()},
        "candidates": [{"variant": item[1], "shrink": item[2],
                        "components": (item[4] if len(item) > 4 else None),
                        "train_pooled_nmse": item[0],
                        "train_lead_nmse": {key: value["pooled_nmse"]
                                            for key, value in item[3]["leads"].items()}}
                       for item in candidates],
        "selected_primary": {"variant": "per-link-phase", "shrink": primary[2],
                             "mean_scale": mean_scale, "inflation": inflation,
                             "train_error_before_calibration": primary[3],
                             "train_error_after_calibration": calibrated_error},
        "selected_ablation": {"variant": "global-kernel", "shrink": ablation[2],
                              "components": ablation[4], "train_error": ablation[3]},
        "train_routes_used": [[int(m), int(r)] for m, r, _ in fit_entries],
        "correlation_estimator": ("rho_hat(m) = mean over TRAIN links and start frames of "
                                  "<h(s), h(s+m)> / tr(C_l), blocked links excluded"),
    }
    return per_link, global_params, selection


# ---------------------------------------------------------------------------
# Numerical proof of the covariance conventions used above
# ---------------------------------------------------------------------------
def psd_root(matrix):
    """Hermitian square root of a PSD matrix (eigenvalue factorisation)."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    matrix = (matrix + matrix.conj().T) * 0.5
    eigenvalues, vectors = np.linalg.eigh(matrix)
    if eigenvalues.min() < -1e-9 * max(1.0, float(eigenvalues.max())):
        raise ValueError("matrix is not PSD")
    return vectors * np.sqrt(np.maximum(eigenvalues, 0.0))[None, :]


def synthetic_ensemble(kernel: TemporalKernel, covariance, sample_frames, target_frame,
                       noise_variance, replications, seed):
    """Exact replications of ``(g(f), Y_1..Y_K)`` from the separable channel model."""
    covariance = np.asarray(covariance, dtype=np.complex128)
    ports = covariance.shape[-1]
    generator = np.random.default_rng(seed)
    # Column form z = g^T: pick R with R R^H = C^T, then E[conj(g_a) g_b] = conj(R R^H) = C.
    factor = np.concatenate([np.sqrt(weight) * psd_root(covariance.T)
                             for weight in kernel.weights], axis=1)
    modes = factor.shape[1]
    roots = np.repeat(np.array(kernel.rates) * np.exp(1j * np.array(kernel.phases)), ports)
    innovation = np.sqrt(1.0 - np.abs(roots) ** 2)
    needed = sorted({int(value) for value in np.asarray(sample_frames).ravel()}
                    | {int(target_frame)})
    frames = np.arange(needed[0], needed[-1] + 1) if len(needed) > 1 else np.array(needed)
    state = (generator.standard_normal((replications, modes))
             + 1j * generator.standard_normal((replications, modes))) / np.sqrt(2.0)
    values = {}
    for frame in frames:
        drive = innovation * (generator.standard_normal((replications, modes))
                              + 1j * generator.standard_normal((replications, modes))) / np.sqrt(2.0)
        state = state * roots + drive
        values[int(frame)] = state @ factor.T
    target = values[int(target_frame)]
    observations = []
    for frame in np.asarray(sample_frames).ravel():
        base = values[int(frame)]
        noise = np.sqrt(noise_variance / 2.0) * (
            generator.standard_normal(base.shape) + 1j * generator.standard_normal(base.shape))
        observations.append(base + noise)
    return target, np.stack(observations, axis=1)


def block_matrices(prior, kernel: TemporalKernel, sample_frames, target_frame, variance):
    """Model blocks ``Psi`` (K*4 x K*4) and ``Phi`` (4 x K*4) of the observations."""
    prior = np.asarray(prior, dtype=np.complex128)
    samples = np.asarray(sample_frames, dtype=np.int64)
    observations = samples.size
    ports = prior.shape[-1]
    lag = samples[None, :] - samples[:, None]        # [i,j] = s_j - s_i
    temporal = kernel.rho(lag)
    psi = np.kron(temporal, prior) + float(variance) * np.eye(observations * ports)
    ahead = kernel.rho(samples - int(target_frame))
    block = ahead[:, None, None] * prior[None]                  # [j, a, b]
    phi = block.transpose(1, 0, 2).reshape(ports, observations * ports)
    return psi, phi


def convention_report(seed=20261129, replications=20000, draws=200000):
    """Prove the row-convention formulas against a synthetic process and ``posterior``.

    Checks
      * ``posterior(mean, cov, draws, seed)`` draws satisfy ``E[conj(ds_a) ds_b] = cov_ab``
        (and not the transposed convention);
      * the model blocks of :func:`predict` reproduce the empirical second moments of
        a synthetic process with known ``C_l`` and kernel;
      * the estimator is orthogonal to the observations and its empirical error
        covariance equals the returned ``Sigma`` in the row convention;
      * the natural mistakes (unconjugated cross block, transposed spatial prior)
        are measurably inconsistent and worse.
    """
    import torch

    from d2d_beamforming._wmmse_ops import posterior

    kernel = TemporalKernel((0.7, 0.3), (0.92, 0.55), (0.9, -1.7))
    generator = np.random.default_rng(seed)
    factor = (generator.standard_normal((N_PORT, N_PORT))
              + 1j * generator.standard_normal((N_PORT, N_PORT))) / np.sqrt(2.0)
    covariance = factor @ factor.conj().T
    covariance = covariance / np.real(np.trace(covariance)) * N_PORT
    noise_variance = 0.4
    sample_frames = np.array([50, 48, 47, 45])
    target_frame = 52
    scale = float(np.abs(covariance).max())

    mean = np.zeros((1, 1, 1, N_PORT), np.complex128)
    variance = covariance.reshape(1, 1, 1, N_PORT, N_PORT).copy()
    draw = posterior(torch.as_tensor(mean), torch.as_tensor(variance), int(draws), 424242)
    drawn = draw[0, :, 0, 0, :].numpy()
    empirical = np.einsum("da,db->ab", drawn.conj(), drawn) / len(drawn)
    row_error = float(np.abs(empirical - covariance).max())
    column_error = float(np.abs(empirical - covariance.conj()).max())

    target, observations = synthetic_ensemble(kernel, covariance, sample_frames, target_frame,
                                              noise_variance, replications, seed + 1)
    stacked = observations.reshape(replications, -1)
    psi_empirical = stacked.conj().T @ stacked / replications
    phi_empirical = target.conj().T @ stacked / replications
    prior_empirical = target.conj().T @ target / replications
    psi_model, phi_model = block_matrices(covariance, kernel, sample_frames, target_frame,
                                         noise_variance)
    psi_error = float(np.abs(psi_empirical - psi_model).max() / np.abs(psi_model).max())
    phi_error = float(np.abs(phi_empirical - phi_model).max() / np.abs(phi_model).max())
    correlation_error = float(np.abs(prior_empirical - covariance).max() / scale)

    def predict_with(prior, psi, phi, correct=True):
        weights = np.linalg.solve(psi, phi.conj().T)                 # Psi^-1 Phi^H
        if correct:
            mean_rows = np.conj(phi @ np.linalg.solve(psi, stacked.conj().T)).T
        else:
            mean_rows = (phi @ np.linalg.solve(psi, stacked.T)).T
        return mean_rows, prior - phi @ weights

    mean_rows, sigma = predict_with(covariance, psi_model, phi_model)
    residual = target - mean_rows
    sigma_empirical = residual.conj().T @ residual / replications
    orthogonality = float(np.abs((residual.T @ stacked.conj()) / replications).max() / scale)
    sigma_error = float(np.abs(sigma_empirical - sigma).max() / scale)
    mse = float(np.mean(np.abs(residual) ** 2))
    mse_zero = float(np.mean(np.abs(target) ** 2))
    plain_mean, _ = predict_with(covariance, psi_model, phi_model, correct=False)
    plain_mse = float(np.mean(np.abs(target - plain_mean) ** 2))
    transposed = covariance.T
    psi_wrong, phi_wrong = block_matrices(transposed, kernel, sample_frames,
                                          target_frame, noise_variance)
    wrong_mean, wrong_sigma = predict_with(transposed, psi_wrong, phi_wrong)
    wrong_residual = target - wrong_mean
    wrong_mse = float(np.mean(np.abs(wrong_residual) ** 2))
    wrong_sigma_empirical = wrong_residual.conj().T @ wrong_residual / replications
    return {
        "posterior_convention": {
            "declared": "covariance_ab = E[conj(s_a) s_b] (row convention)",
            "draws": int(draws),
            "row_convention_max_abs_error": row_error,
            "transposed_convention_max_abs_error": column_error,
            "tolerance": 0.02 * scale,
            "passes": bool(row_error < 0.02 * scale and column_error > 4.0 * row_error),
        },
        "synthetic_process": {
            "kernel": kernel.to_dict(),
            "noise_variance": noise_variance,
            "sample_frames": [int(value) for value in sample_frames],
            "target_frame": int(target_frame),
            "replications": int(replications),
            "spatial_covariance_error": correlation_error,
            "psi_relative_error": psi_error,
            "phi_relative_error": phi_error,
            "blocks_pass": bool(correlation_error < 0.05 and psi_error < 0.05 and phi_error < 0.05),
        },
        "row_estimator": {
            "declared": "mean = conj(Phi Psi^-1 conj(y)); Sigma = C - Phi Psi^-1 Phi^H",
            "orthogonality_relative": orthogonality,
            "sigma_relative_error": sigma_error,
            "mse": mse,
            "mse_zero_prediction": mse_zero,
            "nmse": mse / mse_zero,
            "passes": bool(orthogonality < 0.05 and sigma_error < 0.05),
        },
        "unconjugated_cross_block": {
            "mse": plain_mse,
            "nmse": plain_mse / mse_zero,
            "relative_mse_increase": plain_mse / mse - 1.0,
            "passes": bool(plain_mse > 1.05 * mse),
        },
        "transposed_prior": {
            "mse": wrong_mse,
            "nmse": wrong_mse / mse_zero,
            "sigma_relative_error": float(np.abs(wrong_sigma_empirical - wrong_sigma).max() / scale),
            "relative_mse_increase": wrong_mse / mse - 1.0,
            "passes": bool(wrong_mse > 1.01 * mse
                           and np.abs(wrong_sigma_empirical - wrong_sigma).max() / scale > 0.05),
        },
    }


def carrier_report(window: Window) -> dict:
    """Per-link carrier statistics of one window (diagnostics only)."""
    theta, info = link_carriers(window)
    theta = theta.ravel()
    return {"pairs": info["pairs"], "mean_gap": info["mean_gap"],
            "theta_median": float(np.median(theta)),
            "theta_abs_median": float(np.median(np.abs(theta))),
            "theta_abs_p90": float(np.percentile(np.abs(theta), 90)),
            "theta_at_clip": int(np.sum(np.abs(theta) >= np.pi - 1e-9))}
