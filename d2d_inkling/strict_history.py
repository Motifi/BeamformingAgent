"""Strict four-observation history Gram and next-frame direction targets.

The controlled "replace only the interference direction" experiment keeps the
physical teacher of ``results/inkling/diagnostics/analyze_pilot_spatial_information.py``
fixed and only swaps the 56 interference-link spatial shapes:

    Q_new[r, j] = trace(Q_hist[r, j]) * S_pred[r, j],   r != j

with the eight direct links, the receiver weights, the solver candidates, the
20 fixed-power joint updates, the power normalisation and the scorer untouched.

Conventions (identical to the rest of the repository):
  * raw routes store ``h`` / ``pilot_obs`` with axes ``[frame, Rx, Tx, port]``;
  * ``W[Tx, port]`` is a complex unit direction scaled to ``sqrt(TX_POWER)``;
  * decisions at frame ``d = f - 1`` produce the beam for send frame ``f``;
  * a link row channel is a 1x4 complex row, so its spatial shape is
    ``h^H h / ||h||^2`` (4x4 Hermitian PSD, trace 1, invariant to a global phase).
"""
from pathlib import Path

import numpy as np

from .schema import N_PORT, N_RX, N_TX, TX_POWER

ROOT = Path(__file__).resolve().parent.parent
DIAGNOSTIC_PATH = ROOT / "results/inkling/diagnostics/analyze_pilot_spatial_information.py"
CROSS = ~np.eye(N_RX, N_TX, dtype=bool)
DIRECT = np.arange(N_TX)
HISTORY_DECAY = 0.75
CAND_EIGEN = 4      # eigenvectors of the historical link shape used as leakage probes
CAND_RANDOM = 3     # independent random unit directions used as leakage probes
SHAPE_EPS = 1e-12


def _diagnostic_module():
    """Import the archived diagnostic script so its solver is reused verbatim."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_pilot_spatial_diagnostic", DIAGNOSTIC_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DIAGNOSTIC = None


def solve_candidates(gram, weights):
    """(selected beams, teacher beams) from the archived diagnostic solver, original order.

    ``gram`` [F, 8, 8, 4, 4] is the historical Gram in ORIGINAL Rx/Tx order and
    ``weights`` [8] the receiver rate weights. Returns the 256-candidate selected
    beams [F, 8, 4] and the 20-step refined beams [F, 8, 4] (both unit norm).
    """
    global _DIAGNOSTIC
    if _DIAGNOSTIC is None:
        _DIAGNOSTIC = _diagnostic_module()
    selected, _protect_all = _DIAGNOSTIC.select_beams(gram, weights)
    refined = _DIAGNOSTIC.refine(gram, weights, selected)[20]
    return selected, refined


def history_gram(traj, decisions):
    """Four newest delivered pilot Gram in ORIGINAL Rx/Tx order.

    ``decisions`` are decision frames ``d``; the returned Gram has shape
    [F, 8, 8, 4, 4] and the same decayed-power scaling as the diagnostic script
    (``decay = 0.75 ** n``, normalized, multiplied by ``TX_POWER / noise_w``).
    """
    decisions = np.asarray(decisions, dtype=np.int64)
    period = np.asarray(traj.period, dtype=np.int64)
    delay = np.asarray(traj.delay, dtype=np.int64)
    newest = ((decisions[:, None, None] - delay) // period) * period
    if (newest - 3 * period < 0).any():
        raise ValueError("decision frame does not have four delivered observations")
    obs = traj.pilot_obs.astype(np.complex128)
    rx, tx = np.indices((N_RX, N_TX))
    rows = np.stack([obs[newest - n * period, rx, tx] for n in range(4)])
    rows = rows * np.sqrt(TX_POWER / traj.noise_w)
    decay = HISTORY_DECAY ** np.arange(4)
    decay = decay / decay.sum()
    gram = np.einsum("k,kfrja,kfrjb->frjab", decay, rows.conj(), rows, optimize=True)
    return gram


def gram_shape(gram):
    """Trace-normalised shape [.., 8, 8, 4, 4] and log trace [.., 8, 8].

    Links with a non-positive trace keep an all-zero shape and ``log(eps)`` gain;
    callers must mask them out of shape losses.
    """
    trace = np.trace(gram, axis1=-2, axis2=-1).real
    positive = trace > SHAPE_EPS
    safe = np.where(positive, trace, 1.0)
    shape = gram / safe[..., None, None]
    shape = np.where(positive[..., None, None], shape, 0.0)
    log_gain = np.log(np.where(positive, trace, SHAPE_EPS))
    return shape.astype(np.complex128), log_gain.astype(np.float64), positive


def target_shape(channel_row, order):
    """Next send-frame spatial shape in canonical order and its energy mask.

    ``channel_row`` is the true send-frame channel ``[8, 8, 4]`` of shape
    ``h[r, j]`` in ORIGINAL Row order. ``order`` is a FrameInput canonical order
    (canonical slot -> original index) and is applied to BOTH the Rx and Tx axes
    of the target before forming ``h^H h / ||h||^2``.
    """
    canonical = channel_row[order][:, order]
    energy = np.sum(np.abs(canonical) ** 2, axis=-1)
    positive = energy > SHAPE_EPS
    safe = np.where(positive, energy, 1.0)
    shape = np.einsum("rja,rjb->rjab", canonical.conj(), canonical) / safe[..., None, None]
    shape = np.where(positive[..., None, None], shape, 0.0)
    return shape.astype(np.complex128), positive


def invert_order(order):
    """Canonical slot -> original index ``order`` to original index -> canonical slot."""
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return inverse


def canonical_to_original(matrix, order):
    """Permute a canonical-order [.., 8, 8, 4, 4] tensor back to original Rx/Tx order."""
    inverse = invert_order(order)
    return matrix[..., inverse, :, :, :][..., inverse, :, :]


def original_to_canonical(matrix, order):
    """Permute an original-order [.., 8, 8, 4, 4] tensor into canonical Rx/Tx order."""
    return matrix[..., order, :, :, :][..., order, :, :]


def controlled_gram(gram_original, shape_canonical, order):
    """Replace ONLY the 56 interference-link shapes; keep direct links and traces.

    ``gram_original`` [F, 8, 8, 4, 4]; ``shape_canonical`` [F, 8, 8, 4, 4] is the
    predicted trace-1 shape in the canonical order given by ``order`` [F, 8].
    Returns a new Gram [F, 8, 8, 4, 4] in original order.
    """
    gram_original = np.array(gram_original, dtype=np.complex128, copy=True)
    trace = np.trace(gram_original, axis1=-2, axis2=-1).real
    inverse = np.stack([invert_order(o) for o in order])
    for frame in range(gram_original.shape[0]):
        inverse_frame = inverse[frame]
        shape_original = shape_canonical[frame][inverse_frame][:, inverse_frame]
        gram_original[frame, CROSS] = (
            trace[frame, CROSS][..., None, None] * shape_original[CROSS])
    return gram_original


def leakage_candidates(link_shape_canonical, teacher_canonical, seeds):
    """Unit leakage-probe beams for every canonical interference link.

    ``link_shape_canonical`` [F, 8, 8, 4, 4] historical shape in canonical order,
    ``teacher_canonical`` [F, 8, 4] historical teacher beams (canonical Tx), and
    ``seeds`` [F] deterministic per-frame seeds. Returns complex64
    [F, 8, 8, CAND_EIGEN + 1 + CAND_RANDOM, 4] with candidates for all 64 links
    (only the 56 cross links are used by the direction loss).
    """
    rng = np.random.default_rng(int(seeds[0]))
    frames = link_shape_canonical.shape[0]
    total = CAND_EIGEN + 1 + CAND_RANDOM
    out = np.zeros((frames, N_RX, N_TX, total, N_PORT), np.complex64)
    eye = np.eye(N_TX, dtype=bool)
    for f in range(frames):
        rng = np.random.default_rng(int(seeds[f]) * 1009 + 17)
        for r in range(N_RX):
            for j in range(N_TX):
                if eye[r, j]:
                    continue
                _, vectors = np.linalg.eigh(link_shape_canonical[f, r, j])
                out[f, r, j, :CAND_EIGEN] = vectors[:, ::-1][:, :CAND_EIGEN].T
                out[f, r, j, CAND_EIGEN] = teacher_canonical[f, j]
                random = rng.normal(size=(CAND_RANDOM, N_PORT)) + 1j * rng.normal(
                    size=(CAND_RANDOM, N_PORT))
                random /= np.linalg.norm(random, axis=1, keepdims=True)
                out[f, r, j, CAND_EIGEN + 1:] = random
    return out


def shape_error(pred, target, mask=None):
    """Mean Frobenius norm of the Hermitian shape error (real, PSD-normalised)."""
    error = pred - target
    value = np.sqrt(np.sum(np.abs(error) ** 2, axis=(-2, -1)))
    if mask is not None:
        value = value[mask]
    return value


def leakage_error(pred, target, candidates, mask=None):
    """|v^H (S_pred - S_true) v| for each candidate v, flattened over links."""
    difference = pred - target
    values = np.einsum("...a,...ab,...b->...", candidates.conj(), difference, candidates).real
    if mask is not None:
        values = values[mask]
    return np.abs(values)


def link_masks(canonical_shape_dtype=None):
    """(all, direct, cross) boolean masks over the 8x8 link grid."""
    grid = np.eye(N_RX, N_TX, dtype=bool)
    return np.ones_like(grid, dtype=bool), grid, ~grid
