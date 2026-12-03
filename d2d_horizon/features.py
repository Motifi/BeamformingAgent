"""Event features for the two experiment groups, on the repository's 39-dim layout.

The Inkling front end is unchanged: the numeric tokenizer consumes the same
``FrameInput`` tensors described in ``d2d_inkling/schema.py`` (newest valid
observation in slot 0, canonical role order, standardized per feature). Only the
construction of the event rows differs from ``d2d_inkling.data``:

  * :func:`perfect_input` packs ONE noise-free CSI snapshot (``H[f]`` or an
    earlier ``H[f - k]``) into slot 0 and masks the history slots. Its ``AGE``
    feature is ``target_frame - source_frame`` in frames, so group 1 (source =
    target) and the pure-aging diagnostic (source = target - k) are the same
    code path;
  * :func:`aged_input` packs the four newest DELIVERED pilot observations per
    link (strict window; the fifth older observation is never read) and sets
    ``AGE = target_frame - sample_frame`` for every slot, i.e. the age at the
    SEND frame, not at the decision frame. ``INTERVAL`` is the gap in sample
    frames to the next older observation; the oldest slot has no diff features
    and ``HAS_PREV == False``.

Age is expressed in frames (12 ms each) exactly like ``d2d_inkling.data``, and
all channel quantities use the repository normalization
``y = pilot * sqrt(TX_POWER / noise_w)`` so ``trace = |y|^2 = SNR``-like.
"""
import numpy as np

from d2d_inkling.schema import (
    AGE,
    D_SHAPE,
    D_STRENGTH,
    EPS,
    EVENT_FEATURE_DIM,
    HAS_PREV,
    INTERVAL,
    K_EVENTS,
    LOG_VAR,
    N_PORT,
    N_RX,
    N_TX,
    SHAPE,
    SHAPE_DIM,
    STRENGTH,
    TX_POWER,
    VALID,
    FrameInput,
)

from .panel import Window

_UPPER_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _gram_features(rows):
    """Per-observation (shape, strength, gram) of complex rows ``[..., 4]``.

    ``rows`` already carry the ``sqrt(TX_POWER / noise_w)`` scaling. Returns
    ``shape [..., 16]`` (normalized Gram), ``strength [...] = log(trace + eps)``.
    """
    # Repository convention (d2d_inkling.data.raw_frame_features): the Gram is
    # conj(y)[:, None] * y[None, :], i.e. conj on the FIRST port index, so the
    # packed imaginary parts are those of conj(y_a) * y_b.
    gram = rows[..., :, None].conj() * rows[..., None, :]
    trace = np.real(np.trace(gram, axis1=-2, axis2=-1))
    denom = trace + EPS
    shape = np.empty(rows.shape[:-1] + (SHAPE_DIM,), np.float64)
    shape[..., :4] = np.diagonal(gram, axis1=-2, axis2=-1).real / denom[..., None]
    for pair, (a, b) in enumerate(_UPPER_PAIRS):
        shape[..., 4 + 2 * pair] = gram[..., a, b].real / denom
        shape[..., 5 + 2 * pair] = gram[..., a, b].imag / denom
    return shape, np.log(denom)


def _canonical(raw_events, raw_valid, raw_has_prev, raw_observed, weights):
    from d2d_inkling.canonical import apply_order, compute_canonical_order

    order, swap_groups = compute_canonical_order(weights, raw_events, raw_valid,
                                                raw_has_prev, raw_observed)
    events, valid, has_prev, observed, ordered_weights = apply_order(
        raw_events, raw_valid, raw_has_prev, raw_observed, weights, order)
    return FrameInput(events=np.ascontiguousarray(events, dtype=np.float32),
                      valid=np.ascontiguousarray(valid), has_prev=np.ascontiguousarray(has_prev),
                      observed=np.ascontiguousarray(observed),
                      weights=np.ascontiguousarray(ordered_weights, dtype=np.float32),
                      order=order, swap_groups=swap_groups)


def perfect_input(window: Window, k_events: int = K_EVENTS) -> FrameInput:
    """One noise-free CSI event per link in slot 0; history slots masked.

    ``window.samples[..., 0]`` is the source frame and ``window.rows[..., 0, :]``
    the exact complex row channel. ``AGE`` is ``target_frame - source_frame``.
    """
    if window.samples.shape[2] < 1:
        raise ValueError("a perfect window needs at least one event slot")
    scale = np.sqrt(TX_POWER / window.noise_w)
    rows = window.rows[..., 0, :] * scale
    shape, strength = _gram_features(rows)
    k = int(k_events)
    events = np.zeros((N_RX, N_TX, k, EVENT_FEATURE_DIM), np.float32)
    valid = np.zeros((N_RX, N_TX, k), bool)
    has_prev = np.zeros((N_RX, N_TX, k), bool)
    observed = np.zeros((N_RX, N_TX), bool)
    event = np.zeros((N_RX, N_TX, EVENT_FEATURE_DIM), np.float64)
    event[..., SHAPE] = shape
    event[..., STRENGTH] = strength
    source_frames = window.samples[..., 0]
    if not (source_frames == source_frames[0, 0]).all():
        raise ValueError("a perfect window must use one source frame for every link")
    event[..., AGE] = float(int(window.target_frame) - int(source_frames[0, 0]))
    event[..., LOG_VAR] = np.log(window.pilot_variance)
    event[..., VALID] = 1.0
    events[:, :, 0, :] = event
    valid[:, :, 0] = window.valid[..., 0]
    observed[:, :] = window.valid[..., 0]
    return _canonical(events, valid, has_prev, observed, window.weights)


def aged_input(window: Window, k_events: int = K_EVENTS) -> FrameInput:
    """Strict newest-first four-observation window with age measured at the send frame."""
    k = int(k_events)
    if window.rows.shape[2] < k:
        raise ValueError(f"window has {window.rows.shape[2]} observations, need {k}")
    scale = np.sqrt(TX_POWER / window.noise_w)
    rows = window.rows[..., :k, :] * scale          # [8, 8, k, 4] newest first
    shape, strength = _gram_features(rows)          # [8, 8, k, 16], [8, 8, k]
    samples = window.samples[..., :k]
    valid = np.asarray(window.valid[..., :k], dtype=bool)
    events = np.zeros((N_RX, N_TX, k, EVENT_FEATURE_DIM), np.float32)
    has_prev = np.zeros((N_RX, N_TX, k), bool)
    for t in range(k):
        events[:, :, t, SHAPE] = shape[:, :, t]
        events[:, :, t, STRENGTH] = strength[:, :, t]
        events[:, :, t, AGE] = (window.target_frame - samples[:, :, t])
        events[:, :, t, LOG_VAR] = np.log(window.pilot_variance)
        events[:, :, t, VALID] = 1.0
        if t + 1 < k:
            # Every delivered observation has an older delivery except the
            # oldest slot of the strict window (no fifth sample is read).
            older = valid[:, :, t + 1]
            no_gap = valid[:, :, t] & older
            events[:, :, t, D_SHAPE] = np.where(no_gap[..., None],
                                                shape[:, :, t] - shape[:, :, t + 1], 0.0)
            events[:, :, t, D_STRENGTH] = np.where(no_gap,
                                                   strength[:, :, t] - strength[:, :, t + 1], 0.0)
            events[:, :, t, INTERVAL] = np.where(no_gap, samples[:, :, t] - samples[:, :, t + 1], 0.0)
            events[:, :, t, HAS_PREV] = no_gap
            has_prev[:, :, t] = no_gap
    events[..., VALID] = events[..., VALID] * valid
    events[~valid] = 0.0
    observed = valid.any(-1)
    return _canonical(events, valid, has_prev, observed, window.weights)


def events_without_history(window: Window, k: int = K_EVENTS) -> np.ndarray:
    """Raw (unstandardized) event rows of a window, newest first, for tests."""
    return aged_input(window, k).events


def age_matrix(window: Window, k_events: int = K_EVENTS) -> np.ndarray:
    """Age (ms) of every delivered observation at the send frame, newest first."""
    k = int(k_events)
    return window.ages_ms()[..., :k]
