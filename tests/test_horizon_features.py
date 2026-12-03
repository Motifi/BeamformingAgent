"""Tests for the d2d_horizon CSI-age feature builders and the shared panel.

Run from the repository root (Windows PowerShell):

    $env:PYTHONPATH="$PWD"
    .research/rt-env/Scripts/python.exe -m unittest tests.test_horizon_features -v

Reference implementations this suite is written against:

  * ``d2d_inkling.data.RouteTrajectory.raw_frame_features`` / ``frame_input``
    (the repository's 39-dim pilot-event builder and its canonical wrapper);
  * ``d2d_inkling.schema`` (``SHAPE`` .. ``HAS_PREV`` layout, ``K_EVENTS=4``,
    ``TX_POWER=1e-4`` W);
  * ``d2d_inkling.canonical`` (canonical order, swap groups, ``apply_order``);
  * ``results/inkling/diagnostics/analyze_scheduling_horizon.py`` (the analytic
    causal clock the experiment reuses).

Checklist coverage (numbered as in the review request):

  1 ``LeadOneEquivalenceTest``      - aged_input == repository strict features
  2 ``AgeSemanticsTest``            - AGE = target_frame - sample_frame (frames)
  3 ``StrictWindowTest``            - no fifth observation, oldest-slot contract
  4 ``DiffBookkeepingTest``         - D_SHAPE / D_STRENGTH / INTERVAL / HAS_PREV
  5 ``GramAxisAndConventionTest``   - normalized Gram, axes, complex convention
  6 ``PerfectInputTest``            - noise-free snapshot in slot 0
  7 ``CanonicalOrderTest``          - canonical relabeling, order inverse, groups
  8 ``PanelBookkeepingTest``        - 512 opportunities; ``PanelClockTest`` clock
  9 ``AggregationAndScoringTest``   - route/then-map mean, physical WSR contract

Clock note.  Every ``Window`` in the feature tests is built by
:func:`repository_window`, which implements the registered causal clock
``latest = ((d - delay) // period) * period`` exactly as
``RouteTrajectory.usable_samples`` (``d2d_inkling/data.py``) and
``analyze_scheduling_horizon.py`` do. ``PanelClockTest`` checks that the shared
panel produces the same sample indices and pilot rows.

The one feature-layout bug found and fixed in ``d2d_horizon/features.py`` is the
sign of the six imaginary components of ``SHAPE``/``D_SHAPE``: the builder
formed ``y_a * conj(y_b)`` while the repository forms ``conj(y_a) * y_b``.
``LeadOneEquivalenceTest`` and
``GramAxisAndConventionTest.test_imaginary_parts_use_repository_conjugation``
lock the repository convention in place.
"""
import math
import unittest

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_horizon import panel as horizon_panel
from d2d_horizon.features import aged_input, age_matrix, perfect_input
from d2d_horizon.panel import (K_OBSERVATIONS, LEADS, N_PORT, N_RX, N_TX,
                               RouteView, Window, dev_routes, load_truth,
                               observation_window, perfect_window)
from d2d_inkling.canonical import apply_order
from d2d_inkling.data import RouteTrajectory
from d2d_inkling.schema import (AGE, D_SHAPE, D_STRENGTH, EPS, EVENT_FEATURE_DIM,
                                HAS_PREV, INTERVAL, K_EVENTS, LOG_VAR, SHAPE,
                                SHAPE_DIM, STRENGTH, TX_POWER, VALID)

K = K_EVENTS
assert K == K_OBSERVATIONS == 4
UPPER_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# A representative subset of the 512 shared opportunities: three dev routes and
# three send frames.  Enough to hit every sampling period (1/2/3) and every
# delivery lag (1..6) of the dev corpus without reading all 16 x 32 windows.
ROUTE_INDICES = (0, 5, 11)
FIXED_FRAMES = (32, 47, 63)
# float32 storage bound: |float32(a) - float32(b)| <= 2 * 2**-24 * max(|a|,|b|).
# Measured worst case over the tested windows is 6e-8 (SHAPE differences) and
# 9.5e-7 (STRENGTH differences), so these tolerances are a few ulp, not a
# relaxation of the contract.
F32 = dict(rtol=1e-6, atol=2e-6)
ASSETS = {}


# ---------------------------------------------------------------------------
# Helpers: dev data, the repository clock, hand-side feature recomputation.
# ---------------------------------------------------------------------------
def dev_asset(index):
    """``(view, trajectory, truth)`` of the index-th dev route, loaded once."""
    if index not in ASSETS:
        _map_id, _route, path = dev_routes()[index]
        ASSETS[index] = (RouteView.load(path), RouteTrajectory(path), load_truth(path))
    return ASSETS[index]


def tearDownModule():
    for _view, trajectory, _truth in ASSETS.values():
        trajectory.close()
    ASSETS.clear()


def repository_window(view, target_frame, lead, k=K):
    """The Window panel.observation_window must build, on the repository clock.

    ``latest = ((d - delay) // period) * period`` (newest sample that is on the
    link's sampling grid AND delivered by ``d = f - lead``), then the ``k``
    newest such samples per link, newest first.  Mirrors
    ``d2d_inkling.data.RouteTrajectory.usable_samples`` and the frozen clock
    ``((f - 1 - delay) // period) * period`` of the scheduling study.
    """
    decision = int(target_frame) - int(lead)
    period = np.asarray(view.period, np.int64)
    delay = np.asarray(view.delay, np.int64)
    latest = ((decision - delay) // period) * period
    if (latest < 0).any():
        raise ValueError(f"decision frame {decision} precedes a delivered pilot")
    rx, tx = np.indices((N_RX, N_TX))
    samples = latest[..., None] - period[..., None] * np.arange(k)[None, None, :]
    if (samples < 0).any():
        raise ValueError(f"decision frame {decision} has fewer than {k} observations")
    if (samples + delay[..., None] > decision).any():
        raise ValueError("a pilot was read before delivery")
    rows = np.asarray(view.pilot_obs[samples, rx[..., None], tx[..., None], :],
                      np.complex128)
    return Window(map_id=view.map_id, route=view.route, target_frame=int(target_frame),
                  decision_frame=decision, samples=samples.astype(np.int64), rows=rows,
                  valid=np.ones(samples.shape, bool), period=period, delay=delay,
                  pilot_variance=np.asarray(view.pilot_variance, np.float64),
                  weights=np.asarray(view.weights, np.float64),
                  noise_w=float(view.noise_w))


def gram_of(y):
    """Repository Gram: ``conj(y_a) * y_b`` (d2d_inkling.data.raw_frame_features)."""
    return np.conj(y)[:, None] * y[None, :]


def packed_gram(y):
    """schema.py SHAPE packing of one complex row ``y`` [4] into 16 reals."""
    gram = gram_of(y)
    trace = float(np.trace(gram).real)
    denom = trace + EPS
    out = np.zeros(SHAPE_DIM, np.float64)
    out[:4] = np.real(np.diag(gram)) / denom
    for pair, (a, b) in enumerate(UPPER_PAIRS):
        out[4 + 2 * pair] = gram[a, b].real / denom
        out[5 + 2 * pair] = gram[a, b].imag / denom
    return out, trace


def packed_gram_batch(rows):
    """Vectorized :func:`packed_gram` over ``rows [8, 8, 4]`` -> ``[8, 8, 16]``."""
    rows = np.asarray(rows, np.complex128)
    gram = np.einsum("rjp,rjq->rjpq", np.conj(rows), rows)
    trace = np.real(np.trace(gram, axis1=-2, axis2=-1))
    denom = trace + EPS
    out = np.empty(rows.shape[:-1] + (SHAPE_DIM,), np.float64)
    out[..., :4] = np.real(np.diagonal(gram, axis1=-2, axis2=-1)) / denom[..., None]
    for pair, (a, b) in enumerate(UPPER_PAIRS):
        out[..., 4 + 2 * pair] = gram[..., a, b].real / denom
        out[..., 5 + 2 * pair] = gram[..., a, b].imag / denom
    return out, trace


def slot_of(order, original):
    """Canonical slot index that holds original entity ``original``."""
    return int(np.flatnonzero(np.asarray(order) == int(original))[0])


def inverse_permutation(sigma):
    inv = np.empty(len(sigma), np.int64)
    inv[np.asarray(sigma, np.int64)] = np.arange(len(sigma))
    return inv


def relabel_view(view, sigma):
    """Joint Rx/Tx relabeling of a view (new index i carries old sigma[i])."""
    sigma = np.asarray(sigma, np.int64)
    return RouteView(
        map_id=view.map_id, route=view.route, time=view.time,
        pilot_obs=np.ascontiguousarray(view.pilot_obs[:, sigma][:, :, sigma]),
        period=np.ascontiguousarray(np.asarray(view.period)[sigma][:, sigma]),
        delay=np.ascontiguousarray(np.asarray(view.delay)[sigma][:, sigma]),
        pilot_variance=np.ascontiguousarray(
            np.asarray(view.pilot_variance)[sigma][:, sigma]),
        weights=np.ascontiguousarray(np.asarray(view.weights)[sigma]),
        noise_w=view.noise_w, power_w=view.power_w)


def with_masked_slots(window, keep):
    """Copy of ``window`` whose undelivered slots (``keep == False``) are masked."""
    keep = np.asarray(keep, bool)
    rows = np.array(window.rows, copy=True)
    valid = np.array(window.valid, copy=True) & keep
    rows[~valid] = 0.0
    return Window(map_id=window.map_id, route=window.route,
                  target_frame=window.target_frame,
                  decision_frame=window.decision_frame,
                  samples=np.array(window.samples, copy=True), rows=rows, valid=valid,
                  period=np.array(window.period, copy=True),
                  delay=np.array(window.delay, copy=True),
                  pilot_variance=np.array(window.pilot_variance, copy=True),
                  weights=np.array(window.weights, copy=True), noise_w=window.noise_w)


def symmetric_view(frames=14):
    """Synthetic whitelisted view in which entities 6 and 7 are interchangeable.

    Every link touching entity 6 or 7 carries the same pilot row and pilot
    variance, the two entities share one rate weight, and the sampling grid is
    period 1 / delay 0, so a joint swap of 6 and 7 leaves every allowed input
    byte-identical (a swap group must form).
    """
    rng = np.random.default_rng(20241129)
    base = (rng.normal(size=(frames, N_RX, N_TX, N_PORT))
            + 1j * rng.normal(size=(frames, N_RX, N_TX, N_PORT)))
    pilot = np.empty_like(base)
    variance = np.empty((N_RX, N_TX), np.float64)
    for r in range(N_RX):
        for j in range(N_TX):
            rr = 6 if r == 7 else r
            jj = 6 if j == 7 else j
            pilot[:, r, j, :] = base[:, rr, jj, :]
            variance[r, j] = 1e-9 * (1.0 + 0.25 * rr + 0.5 * jj)
    return RouteView(
        map_id=9000, route=0, time=np.arange(frames) * 0.012, pilot_obs=pilot,
        period=np.ones((N_RX, N_TX), np.int64),
        delay=np.zeros((N_RX, N_TX), np.int64), pilot_variance=variance,
        weights=np.array([4.0, 3.0, 2.0, 1.5, 1.2, 1.1, 0.5, 0.5], np.float64),
        noise_w=float(TX_POWER), power_w=float(TX_POWER))


def matched_beams(channel):
    """Unit-power beams matched (row channel, no conjugation) to each Tx's best row."""
    channel = np.asarray(channel, np.complex128)
    beams = np.zeros((len(channel), N_TX, N_PORT), np.complex128)
    for i in range(len(channel)):
        for j in range(N_TX):
            rows = channel[i, :, j]
            norms = (np.abs(rows) ** 2).sum(-1)
            best = int(np.argmax(norms))
            if not norms[best] > 0:
                raise ValueError(f"frame {i} Tx {j}: every row channel is zero")
            beams[i, j] = np.sqrt(TX_POWER) * np.conj(rows[best]) / np.sqrt(norms[best])
    return beams


def rates_from(beams, channel, weights, noise_w):
    """Hand recomputation of the repository rate model (``score_physical``)."""
    received = np.abs(np.einsum("frtp,ftp->frt", channel, beams)) ** 2
    ids = np.arange(N_RX)
    signal = received[:, ids, ids]
    interference = received.sum(-1) - signal
    return np.log2(1.0 + signal / (float(noise_w) + interference))


def assert_frame_inputs_equal(test, got, want, msg=""):
    """Byte-exact comparison of the five FrameInput arrays."""
    for name in ("events", "valid", "has_prev", "observed", "weights"):
        test.assertEqual(getattr(got, name).tobytes(), getattr(want, name).tobytes(),
                         f"{msg}: {name} differs")


# ---------------------------------------------------------------------------
# Checklist 1: exact reproduction of the repository layout at lead 1.
# ---------------------------------------------------------------------------
class LeadOneEquivalenceTest(unittest.TestCase):
    """Checklist 1: aged_input(lead=1) == RouteTrajectory strict features.

    No legitimate difference exists at lead 1, so the comparison is exact rather
    than "up to a documented difference":

      * ``AGE``: the repository writes ``(d + 1) - s``, the new builder writes
        ``target_frame - s``.  With ``lead = 1`` we have ``target_frame = d + 1``,
        so both are the same integer; for ``lead > 1`` they must differ by
        exactly ``lead - 1`` (``AgeSemanticsTest``).  Nothing else in the 39-dim
        layout depends on the decision-frame convention.
      * the strict four-observation window, ``INTERVAL``/``HAS_PREV`` (the oldest
        slot has no predecessor), ``LOG_VAR`` and the canonical order depend only
        on whitelisted inputs and coincide.

    The only difference the first version of ``d2d_horizon/features.py`` had was
    the sign of the six imaginary components of ``SHAPE``/``D_SHAPE`` (it formed
    ``y_a * conj(y_b)``; the repository forms ``conj(y_a) * y_b``).  That was a
    layout inconsistency, is fixed in ``features.py``, and is locked by
    ``GramAxisAndConventionTest`` so it cannot silently return.
    """

    def test_aged_input_equals_repository_strict_frame_input(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, trajectory, _truth = dev_asset(index)
            for f in FIXED_FRAMES:
                d = f - 1
                with self.subTest(map=map_id, route=route, f=f):
                    window = repository_window(view, f, 1)
                    got = aged_input(window)
                    want = trajectory.frame_input(d, K, strict_window=True)
                    self.assertEqual(got.events.dtype, np.float32)
                    self.assertEqual(got.weights.dtype, np.float32)
                    self.assertEqual(got.valid.dtype, bool)
                    self.assertEqual(got.events.shape,
                                     (N_RX, N_TX, K, EVENT_FEATURE_DIM))
                    np.testing.assert_array_equal(got.order, want.order)
                    self.assertEqual(got.swap_groups, want.swap_groups)
                    assert_frame_inputs_equal(self, got, want,
                                              msg=f"{map_id}-{route} f={f}")

    def test_original_order_arrays_match_after_the_canonical_permutation(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, trajectory, _truth = dev_asset(index)
            for f in FIXED_FRAMES:
                with self.subTest(map=map_id, route=route, f=f):
                    got = aged_input(repository_window(view, f, 1))
                    raw = trajectory.raw_frame_features(f - 1, K, strict_window=True)
                    order = got.order
                    np.testing.assert_array_equal(raw.events[order][:, order],
                                                  got.events)
                    np.testing.assert_array_equal(raw.valid[order][:, order],
                                                  got.valid)
                    np.testing.assert_array_equal(raw.has_prev[order][:, order],
                                                  got.has_prev)
                    np.testing.assert_array_equal(raw.observed[order][:, order],
                                                  got.observed)
                    np.testing.assert_array_equal(np.float32(raw.weights)[order],
                                                  got.weights)
                    # the same permuted arrays are what canonical.apply_order gives
                    expected = apply_order(raw.events, raw.valid, raw.has_prev,
                                           raw.observed, raw.weights, order)
                    for name, want in zip(("events", "valid", "has_prev", "observed"),
                                          expected[:4]):
                        self.assertEqual(getattr(got, name).tobytes(), want.tobytes(),
                                         name)


# ---------------------------------------------------------------------------
# Checklist 2: AGE is measured at the send frame, in frames (12 ms).
# ---------------------------------------------------------------------------
class AgeSemanticsTest(unittest.TestCase):
    """Checklist 2: AGE = target_frame - sample_frame, never (d + 1) - sample."""

    def test_age_is_send_frame_minus_sample_frame(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            for lead in LEADS:
                for f in FIXED_FRAMES:
                    with self.subTest(map=map_id, route=route, f=f, lead=lead):
                        window = repository_window(view, f, lead)
                        self.assertEqual(window.lead, lead)
                        self.assertEqual(window.decision_frame, f - lead)
                        got = aged_input(window)
                        samples = window.samples[got.order][:, got.order]
                        expected = (window.target_frame - samples).astype(np.int64)
                        stored = got.events[..., AGE].astype(np.int64)
                        np.testing.assert_array_equal(stored, expected)
                        self.assertTrue((stored > 0).all())
                        # the decision-frame age (d + 1) - s is off by lead - 1
                        decision_age = (window.decision_frame + 1
                                        - samples).astype(np.int64)
                        np.testing.assert_array_equal(stored - decision_age, lead - 1)
                        if lead > 1:
                            self.assertTrue((stored != decision_age).all())

    def test_age_matches_the_route_time_axis_in_12ms_frames(self):
        for index in ROUTE_INDICES[:2]:
            _map_id, _route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            self.assertAlmostEqual(horizon_panel.FRAME_MS, 12.0)
            self.assertAlmostEqual(horizon_panel.FRAME_SECONDS, 0.012)
            for lead in LEADS:
                window = repository_window(view, 47, lead)
                got = aged_input(window)
                samples = window.samples[got.order][:, got.order]
                seconds = view.time[window.target_frame] - view.time[samples]
                np.testing.assert_allclose(
                    got.events[..., AGE].astype(np.float64)
                    * horizon_panel.FRAME_SECONDS,
                    seconds, rtol=0, atol=1e-12)
                # the helper exposes the same quantity in milliseconds
                expected_ms = age_matrix(window)[got.order][:, got.order]
                np.testing.assert_allclose(
                    got.events[..., AGE].astype(np.float64) * horizon_panel.FRAME_MS,
                    expected_ms, rtol=0, atol=1e-9)

    def test_newest_age_equals_lead_plus_delivery_lag(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            period = np.asarray(view.period, np.int64)
            delay = np.asarray(view.delay, np.int64)
            for lead in LEADS:
                for f in FIXED_FRAMES:
                    with self.subTest(map=map_id, route=route, f=f, lead=lead):
                        d = f - lead
                        window = repository_window(view, f, lead)
                        got = aged_input(window)
                        order = got.order
                        newest = ((d - delay) // period) * period
                        expected = (lead + (d - newest))[order][:, order]
                        ages = got.events[..., AGE].astype(np.int64)
                        np.testing.assert_array_equal(ages[..., 0], expected)
                        # monotonic: an older observation has a strictly larger age
                        self.assertTrue((np.diff(ages, axis=-1) > 0).all())
                        # even the newest observation is older than the cutoff
                        self.assertTrue((ages[..., 0] > lead).all())
                        # consecutive delivered samples are one period apart
                        np.testing.assert_array_equal(
                            np.diff(window.samples, axis=-1),
                            -np.broadcast_to(period[..., None],
                                             window.samples.shape[:-1] + (K - 1,)))
                        self.assertTrue((np.diff(ages, axis=-1)
                                         == period[order][:, order][..., None]).all())


# ---------------------------------------------------------------------------
# Checklist 3: strict window, the fifth observation is never read.
# ---------------------------------------------------------------------------
class StrictWindowTest(unittest.TestCase):
    """Checklist 3: exactly four delivered observations, no fifth, no future."""

    def test_fifth_oldest_usable_sample_is_never_read(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, trajectory, _truth = dev_asset(index)
            for lead in (1, 4):
                f = 48
                d = f - lead
                with self.subTest(map=map_id, route=route, lead=lead):
                    window = repository_window(view, f, lead)
                    base = aged_input(window)
                    fifth = window.samples[..., K - 1] - np.asarray(view.period)
                    self.assertTrue((fifth >= 0).all())
                    for r in range(N_RX):
                        for j in range(N_TX):
                            usable = trajectory.usable_samples(r, j, d)
                            self.assertIn(int(fifth[r, j]), usable)
                            self.assertNotIn(int(fifth[r, j]),
                                             window.samples[r, j].tolist())
                    tainted = np.array(view.pilot_obs, copy=True)
                    rx, tx = np.indices((N_RX, N_TX))
                    tainted[fifth, rx, tx, :] = 1234.5 - 6789.25j
                    self.assertFalse(np.array_equal(tainted, view.pilot_obs))
                    moved = aged_input(
                        repository_window(view.with_pilots(tainted), f, lead))
                    assert_frame_inputs_equal(self, moved, base,
                                              msg="fifth sample tainted")
                    np.testing.assert_array_equal(moved.order, base.order)

    def test_undelivered_and_future_pilots_are_never_read(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, trajectory, _truth = dev_asset(index)
            for lead in (1, 8):
                f = 48
                with self.subTest(map=map_id, route=route, lead=lead):
                    window = repository_window(view, f, lead)
                    base = aged_input(window)
                    keep = np.zeros((view.n_frames, N_RX, N_TX), bool)
                    for r in range(N_RX):
                        for j in range(N_TX):
                            keep[window.samples[r, j], r, j] = True
                    # everything else: undelivered earlier frames, frames after
                    # the decision frame, off-grid samples of every link.
                    self.assertGreater(int((~keep).sum()), 0)
                    self.assertEqual(int(keep.sum()), N_RX * N_TX * K)
                    for r in range(N_RX):
                        for j in range(N_TX):
                            usable = trajectory.usable_samples(r, j,
                                                             window.decision_frame)
                            self.assertTrue(set(window.samples[r, j].tolist())
                                            <= set(usable))
                    tainted = np.array(view.pilot_obs, copy=True)
                    tainted[~keep] = -987.0 + 654.0j
                    self.assertFalse(np.array_equal(tainted, view.pilot_obs))
                    moved = aged_input(
                        repository_window(view.with_pilots(tainted), f, lead))
                    assert_frame_inputs_equal(self, moved, base,
                                              msg="undelivered pilots tainted")
                    np.testing.assert_array_equal(moved.order, base.order)

    def test_delivered_sample_change_is_visible(self):
        view, _trajectory, _truth = dev_asset(0)
        f, lead = 48, 2
        window = repository_window(view, f, lead)
        base = aged_input(window)
        r, j, t = 3, 5, 1
        tainted = np.array(view.pilot_obs, copy=True)
        tainted[window.samples[r, j, t], r, j, :] += 1.0 + 0.5j
        moved = aged_input(repository_window(view.with_pilots(tainted), f, lead))
        cr, cj = slot_of(base.order, r), slot_of(base.order, j)
        self.assertFalse(np.array_equal(moved.events, base.events))
        self.assertFalse(np.array_equal(moved.events[cr, cj, t, SHAPE],
                                        base.events[cr, cj, t, SHAPE]))
        # age and sampling interval of that slot are untouched
        self.assertEqual(float(moved.events[cr, cj, t, AGE]),
                         float(base.events[cr, cj, t, AGE]))
        self.assertEqual(float(moved.events[cr, cj, t, INTERVAL]),
                         float(base.events[cr, cj, t, INTERVAL]))

    def test_oldest_slot_has_no_predecessor(self):
        for index in ROUTE_INDICES[:2]:
            view, _trajectory, _truth = dev_asset(index)
            for lead in (1, 8):
                window = repository_window(view, 63, lead)
                got = aged_input(window)
                last = K - 1
                with self.subTest(index=index, lead=lead):
                    self.assertFalse(got.has_prev[..., last].any())
                    self.assertFalse(got.events[..., last, D_SHAPE].any())
                    self.assertFalse(got.events[..., last, D_STRENGTH].any())
                    self.assertFalse(got.events[..., last, INTERVAL].any())
                    self.assertFalse(got.events[..., last, HAS_PREV].any())
                    # slot 3 holds the 4th newest delivered sample, not the 5th
                    order = got.order
                    fourth = window.samples[order][:, order][..., last]
                    for (r, j) in ((0, 0), (2, 5), (7, 7)):
                        cr, cj = slot_of(order, r), slot_of(order, j)
                        expected, trace = packed_gram(
                            np.asarray(view.pilot_obs[int(fourth[cr, cj]), r, j],
                                       np.complex128)
                            * np.sqrt(TX_POWER / float(view.noise_w)))
                        np.testing.assert_allclose(got.events[cr, cj, last, SHAPE],
                                                   expected, **F32)
                        self.assertAlmostEqual(
                            float(got.events[cr, cj, last, STRENGTH]),
                            math.log(trace + EPS), delta=1e-5)
                        # the 5th sample is a different observation
                        fifth = int(fourth[cr, cj]) - int(window.period[r, j])
                        self.assertGreaterEqual(fifth, 0)
                        other, _ = packed_gram(
                            np.asarray(view.pilot_obs[fifth, r, j], np.complex128)
                            * np.sqrt(TX_POWER / float(view.noise_w)))
                        self.assertFalse(np.allclose(expected, other))

    def test_non_strict_repository_window_really_reads_the_fifth(self):
        """Contrast: the repository's non-strict mode differences the oldest slot
        against the 5th sample, so the strict builder demonstrably drops it."""
        _view, trajectory, _truth = dev_asset(0)
        d = 47
        lax = trajectory.frame_input(d, K, strict_window=False)
        strict = trajectory.frame_input(d, K, strict_window=True)
        self.assertTrue(lax.has_prev[..., K - 1].all())
        self.assertFalse(strict.has_prev[..., K - 1].any())
        self.assertFalse(strict.events[..., K - 1, D_SHAPE].any())
        self.assertFalse(strict.events[..., K - 1, D_STRENGTH].any())
        self.assertTrue(lax.events[..., K - 1, D_SHAPE].any())


# ---------------------------------------------------------------------------
# Checklist 4: diff / interval bookkeeping, including invalid slots.
# ---------------------------------------------------------------------------
class DiffBookkeepingTest(unittest.TestCase):
    """Checklist 4: consecutive-slot differences and sampling intervals."""

    def test_consecutive_slot_differences(self):
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            for lead in LEADS:
                with self.subTest(map=map_id, route=route, lead=lead):
                    window = repository_window(view, 48, lead)
                    got = aged_input(window)
                    self.assertTrue(got.valid.all())
                    events = got.events
                    samples = window.samples[got.order][:, got.order]
                    for t in range(K - 1):
                        np.testing.assert_allclose(
                            events[..., t, D_SHAPE],
                            events[..., t, SHAPE] - events[..., t + 1, SHAPE],
                            err_msg=f"D_SHAPE slot {t}", **F32)
                        np.testing.assert_allclose(
                            events[..., t, D_STRENGTH],
                            events[..., t, STRENGTH] - events[..., t + 1, STRENGTH],
                            err_msg=f"D_STRENGTH slot {t}", **F32)
                        np.testing.assert_array_equal(
                            events[..., t, INTERVAL].astype(np.int64),
                            samples[..., t] - samples[..., t + 1])
                        self.assertTrue(got.has_prev[..., t].all())
                        np.testing.assert_array_equal(
                            events[..., t, HAS_PREV],
                            np.ones((N_RX, N_TX), np.float32))
                    # the oldest slot carries no diff features at all
                    self.assertFalse(got.has_prev[..., K - 1].any())
                    self.assertFalse(events[..., K - 1, D_SHAPE].any())
                    self.assertFalse(events[..., K - 1, D_STRENGTH].any())
                    self.assertFalse(events[..., K - 1, INTERVAL].any())

    def test_invalid_slots_are_zero_and_have_no_predecessor(self):
        view, _trajectory, _truth = dev_asset(0)
        window = repository_window(view, 48, 2)
        keep = np.ones((N_RX, N_TX, K), bool)
        keep[..., K - 1] = False          # every link has only 3 delivered samples
        keep[2, 5, 1:] = False            # link (2, 5) has only one delivered sample
        partial = with_masked_slots(window, keep)
        got = aged_input(partial)
        order = got.order
        valid = keep[order][:, order]
        np.testing.assert_array_equal(got.valid, valid)
        expected_prev = np.zeros(valid.shape, bool)
        expected_prev[..., :K - 1] = valid[..., :K - 1] & valid[..., 1:]
        np.testing.assert_array_equal(got.has_prev, expected_prev)
        np.testing.assert_array_equal(got.observed, valid.any(-1))
        # undelivered slots are exactly zero, including VALID
        self.assertFalse(got.events[~valid].any())
        np.testing.assert_array_equal(got.events[..., VALID], valid.astype(np.float32))
        # a delivered slot without a delivered predecessor has zero diff features
        no_gap = valid[..., :K - 1] & ~valid[..., 1:]
        self.assertTrue(no_gap.any())
        self.assertFalse(got.events[..., :K - 1, D_SHAPE][no_gap].any())
        self.assertFalse(got.events[..., :K - 1, D_STRENGTH][no_gap].any())
        self.assertFalse(got.events[..., :K - 1, INTERVAL][no_gap].any())
        self.assertFalse(got.events[..., :K - 1, HAS_PREV][no_gap].any())
        # the link with a single delivered sample keeps exactly that payload
        cr, cj = slot_of(order, 2), slot_of(order, 5)
        self.assertTrue(got.valid[cr, cj, 0])
        self.assertFalse(got.valid[cr, cj, 1:].any())
        self.assertFalse(got.has_prev[cr, cj].any())
        self.assertFalse(got.events[cr, cj, 1:].any())
        self.assertEqual(float(got.events[cr, cj, 0, VALID]), 1.0)
        self.assertGreater(float(got.events[cr, cj, 0, STRENGTH]), -1e9)


# ---------------------------------------------------------------------------
# Checklist 5: normalized Gram, port order and the complex convention.
# ---------------------------------------------------------------------------
class GramAxisAndConventionTest(unittest.TestCase):
    """Checklist 5: SHAPE/STRENGTH/LOG_VAR/VALID by direct recomputation.

    ``SHAPE`` is the trace-normalized Gram of ``sqrt(TX_POWER / noise_w) * y``
    where ``y = pilot_obs[s, rx, tx, :]`` is the complex *row* channel over the
    four Tx ports (port index last, i.e. the ``[rx, tx, port]`` axis order of the
    route array).  The Gram is the repository's ``conj(y_a) * y_b``; the beam
    model itself uses ``h`` as a row without conjugation (``schema.py`` /
    ``panel.py`` docstrings, exercised by ``AggregationAndScoringTest``).
    """

    def test_shape_strength_and_logvar_from_pilot_rows(self):
        for index in ROUTE_INDICES[:2]:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            window = repository_window(view, 47, 2)
            got = aged_input(window)
            self.assertEqual(window.noise_w, view.noise_w)
            for (r, j) in ((0, 0), (3, 5), (7, 7), (1, 4)):
                cr, cj = slot_of(got.order, r), slot_of(got.order, j)
                for t in range(K):
                    with self.subTest(map=map_id, route=route, link=(r, j), slot=t):
                        sample = int(window.samples[r, j, t])
                        # features read the panel rows, i.e. the raw pilot rows
                        np.testing.assert_array_equal(
                            window.rows[r, j, t], view.pilot_obs[sample, r, j])
                        self.assertEqual(int(got.events[cr, cj, t, AGE]),
                                         window.target_frame - sample)
                        y = np.asarray(view.pilot_obs[sample, r, j], np.complex128) \
                            * np.sqrt(TX_POWER / float(view.noise_w))
                        shape, trace = packed_gram(y)
                        np.testing.assert_allclose(got.events[cr, cj, t, SHAPE],
                                                   shape, **F32)
                        self.assertAlmostEqual(
                            float(got.events[cr, cj, t, STRENGTH]),
                            math.log(trace + EPS), delta=1e-5)
                        self.assertAlmostEqual(
                            float(got.events[cr, cj, t, LOG_VAR]),
                            math.log(float(view.pilot_variance[r, j])), delta=1e-5)
                        self.assertEqual(float(got.events[cr, cj, t, VALID]), 1.0)

    def test_shape_is_the_trace_normalized_gram_in_port_order(self):
        view, _trajectory, _truth = dev_asset(0)
        window = repository_window(view, 47, 2)
        got = aged_input(window)
        self.assertFalse(np.iscomplexobj(got.events))
        self.assertEqual(got.events.dtype, np.float32)
        self.assertEqual(got.events[..., SHAPE].shape[-1], SHAPE_DIM)
        self.assertEqual(SHAPE_DIM, 16)
        self.assertTrue(np.isfinite(got.events).all())
        for (r, j, t) in ((0, 0, 0), (3, 5, 2), (6, 2, 3)):
            cr, cj = slot_of(got.order, r), slot_of(got.order, j)
            sample = int(window.samples[r, j, t])
            y = np.asarray(view.pilot_obs[sample, r, j], np.complex128) \
                * np.sqrt(TX_POWER / float(view.noise_w))
            gram = gram_of(y)
            trace = float(np.trace(gram).real)
            shape = got.events[cr, cj, t, SHAPE].astype(np.float64)
            # 4 normalized diagonal reals, in the stored [rx, tx, port] order
            np.testing.assert_allclose(shape[:4],
                                       (np.abs(y) ** 2) / (trace + EPS), **F32)
            np.testing.assert_allclose(shape[:4].sum(), 1.0, rtol=1e-6, atol=0)
            self.assertGreater(shape[0], 0.0)
            # 12 packed off-diagonal reals in the documented pair order
            for pair, (a, b) in enumerate(UPPER_PAIRS):
                self.assertAlmostEqual(float(shape[4 + 2 * pair]),
                                       gram[a, b].real / (trace + EPS), delta=1e-6)
                self.assertAlmostEqual(float(shape[5 + 2 * pair]),
                                       gram[a, b].imag / (trace + EPS), delta=1e-6)
            # a permuted port axis would pack a different Gram (the diagonal
            # reals are |y_p|^2 / trace in stored port order)
            shuffled = np.asarray(view.pilot_obs[sample, r, j], np.complex128)
            shuffled = shuffled[[1, 0, 2, 3]] * np.sqrt(TX_POWER / float(view.noise_w))
            other, other_trace = packed_gram(shuffled)
            self.assertFalse(np.allclose(shape, other))
            np.testing.assert_allclose(
                other[:4], (np.abs(shuffled) ** 2) / (other_trace + EPS), **F32)

    def test_imaginary_parts_use_repository_conjugation(self):
        """The Gram is ``conj(y_a) * y_b`` as in d2d_inkling.data, not its transpose.

        This is exactly the sign that the first version of
        ``d2d_horizon/features.py`` had inverted.
        """
        view, _trajectory, _truth = dev_asset(0)
        window = repository_window(view, 47, 1)
        got = aged_input(window)
        checked = 0
        for (r, j) in ((0, 0), (2, 3), (5, 6), (7, 1)):
            cr, cj = slot_of(got.order, r), slot_of(got.order, j)
            for t in range(K):
                sample = int(window.samples[r, j, t])
                y = np.asarray(view.pilot_obs[sample, r, j], np.complex128) \
                    * np.sqrt(TX_POWER / float(view.noise_w))
                gram = gram_of(y)
                trace = float(np.trace(gram).real)
                stored = got.events[cr, cj, t, SHAPE].astype(np.float64)
                for pair, (a, b) in enumerate(UPPER_PAIRS):
                    repository = float(gram[a, b].imag) / (trace + EPS)
                    transposed = float((y[a] * np.conj(y[b])).imag) / (trace + EPS)
                    self.assertAlmostEqual(float(stored[5 + 2 * pair]), repository,
                                           delta=1e-6)
                    if abs(repository) > 1e-3:
                        checked += 1
                        self.assertGreater(abs(stored[5 + 2 * pair] - transposed),
                                           1e-3)
                        break
        # the data really discriminates the two conventions
        self.assertGreaterEqual(checked, 3)

    def test_valid_only_on_delivered_slots(self):
        view, _trajectory, _truth = dev_asset(0)
        window = repository_window(view, 47, 4)
        keep = np.ones((N_RX, N_TX, K), bool)
        keep[:, :, 2:] = False
        got = aged_input(with_masked_slots(window, keep))
        valid = keep[got.order][:, got.order]
        np.testing.assert_array_equal(got.events[..., VALID],
                                      valid.astype(np.float32))
        self.assertFalse(got.events[~valid].any())
        self.assertTrue(got.events[valid][:, SHAPE].any())
        self.assertTrue((got.events[valid][:, AGE] > 0).all())


# ---------------------------------------------------------------------------
# Checklist 6: perfect_input carries one noise-free snapshot in slot 0.
# ---------------------------------------------------------------------------
class PerfectInputTest(unittest.TestCase):
    """Checklist 6: AGE 0 (or k), single valid slot, truth Grams, invariance."""

    def _check_slot_zero(self, view, truth, target_frame, source_frame):
        window = perfect_window(view, target_frame, truth[source_frame], source_frame)
        got = perfect_input(window)
        order = got.order
        canonical_truth = np.asarray(truth[source_frame], np.complex128)[order][:, order]
        scale = np.sqrt(TX_POWER / float(view.noise_w))
        np.testing.assert_array_equal(
            got.events[..., 0, AGE].astype(np.int64),
            np.full((N_RX, N_TX), target_frame - source_frame, np.int64))
        np.testing.assert_array_equal(got.events[..., 0, VALID],
                                      np.ones((N_RX, N_TX), np.float32))
        np.testing.assert_array_equal(got.valid[..., 0],
                                      np.ones((N_RX, N_TX), bool))
        self.assertFalse(got.valid[..., 1:].any())
        self.assertFalse(got.events[..., 1:, :].any())
        self.assertFalse(got.has_prev.any())
        np.testing.assert_array_equal(got.observed, np.ones((N_RX, N_TX), bool))
        self.assertFalse(got.events[..., 0, D_SHAPE].any())
        self.assertFalse(got.events[..., 0, D_STRENGTH].any())
        self.assertFalse(got.events[..., 0, INTERVAL].any())
        self.assertFalse(got.events[..., 0, HAS_PREV].any())
        rows = canonical_truth * scale
        shapes, traces = packed_gram_batch(rows)
        np.testing.assert_allclose(got.events[..., 0, SHAPE], shapes, **F32)
        np.testing.assert_allclose(
            got.events[..., 0, STRENGTH].astype(np.float64),
            np.log(traces + EPS), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            got.events[..., 0, LOG_VAR].astype(np.float64),
            np.log(np.asarray(view.pilot_variance, np.float64)[order][:, order]),
            rtol=1e-6, atol=1e-6)
        return got

    def test_zero_age_event_carries_the_send_frame_channel(self):
        for index in ROUTE_INDICES[:2]:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, truth = dev_asset(index)
            for f in FIXED_FRAMES:
                with self.subTest(map=map_id, route=route, f=f):
                    self._check_slot_zero(view, truth, f, f)

    def test_age_tracks_the_source_frame_offset(self):
        view, _trajectory, truth = dev_asset(0)
        f = 48
        scale = np.sqrt(TX_POWER / float(view.noise_w))
        for k in (1, 2, 4, 8):
            with self.subTest(k=k):
                got = self._check_slot_zero(view, truth, f, f - k)
                np.testing.assert_array_equal(
                    got.events[..., 0, AGE].astype(np.int64),
                    np.full((N_RX, N_TX), k, np.int64))
                # the payload is the OLD channel, not the send frame
                older = np.asarray(truth[f - k], np.complex128)[got.order][:, got.order]
                shapes, _traces = packed_gram_batch(older * scale)
                np.testing.assert_allclose(got.events[..., 0, SHAPE], shapes, **F32)
                newer = np.asarray(truth[f], np.complex128)[got.order][:, got.order]
                other, _ = packed_gram_batch(newer * scale)
                self.assertFalse(np.array_equal(got.events[..., 0, SHAPE],
                                                other))

    def test_invariant_to_pilots_and_to_other_frames(self):
        view, _trajectory, truth = dev_asset(0)
        f = 48
        base = perfect_input(perfect_window(view, f, truth[f], f))
        # (a) delivered pilots are irrelevant for a noise-free snapshot
        tainted_pilots = np.full_like(np.asarray(view.pilot_obs), 42.0 - 17.0j)
        tainted = perfect_input(perfect_window(view.with_pilots(tainted_pilots),
                                               f, truth[f], f))
        assert_frame_inputs_equal(self, tainted, base, msg="pilot_obs tainted")
        np.testing.assert_array_equal(tainted.order, base.order)
        # (b) every other frame of h is irrelevant too
        other_truth = np.array(truth, copy=True)
        other_truth[:] = -3.5 + 2.25j
        other_truth[f] = truth[f]
        moved = perfect_input(perfect_window(view, f, other_truth[f], f))
        assert_frame_inputs_equal(self, moved, base, msg="other h frames tainted")
        self.assertFalse(np.array_equal(other_truth, truth))
        # (c) but the source frame itself is the event payload
        wrong = perfect_input(perfect_window(view, f, truth[f - 1], f - 1))
        self.assertFalse(np.array_equal(wrong.events[..., 0, SHAPE],
                                        base.events[..., 0, SHAPE]))
        # (d) a snapshot from the future is rejected
        with self.assertRaises(ValueError):
            perfect_window(view, f - 1, truth[f], f)


# ---------------------------------------------------------------------------
# Checklist 7: canonical order, order inversion and swap groups.
# ---------------------------------------------------------------------------
class CanonicalOrderTest(unittest.TestCase):
    """Checklist 7: both builders feed the canonical relabeling consistently."""

    SIGMA = np.array([5, 0, 7, 2, 1, 6, 3, 4], np.int64)

    def test_joint_relabeling_leaves_canonical_inputs_identical(self):
        for index in ROUTE_INDICES[:2]:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, truth = dev_asset(index)
            moved_view = relabel_view(view, self.SIGMA)
            for f in (32, 48):
                with self.subTest(map=map_id, route=route, f=f):
                    for lead in (1, 4):
                        base = aged_input(repository_window(view, f, lead))
                        moved = aged_input(repository_window(moved_view, f, lead))
                        assert_frame_inputs_equal(self, moved, base,
                                                  msg=f"aged lead {lead}")
                        self.assertEqual(moved.swap_groups, base.swap_groups)
                        # order inverts: canonical slot i holds the relabeled
                        # image of the entity that occupied slot i before
                        np.testing.assert_array_equal(
                            moved.order,
                            inverse_permutation(self.SIGMA)[base.order])
                        # weights are permuted consistently on both sides
                        np.testing.assert_array_equal(
                            base.weights, np.float32(view.weights[base.order]))
                        np.testing.assert_array_equal(
                            moved.weights,
                            np.float32(moved_view.weights[moved.order]))
                        np.testing.assert_array_equal(moved.weights, base.weights)
                    base_perfect = perfect_input(perfect_window(view, f, truth[f], f))
                    moved_truth = np.ascontiguousarray(
                        truth[:, self.SIGMA][:, :, self.SIGMA])
                    moved_perfect = perfect_input(
                        perfect_window(moved_view, f, moved_truth[f], f))
                    assert_frame_inputs_equal(self, moved_perfect, base_perfect,
                                              msg="perfect")
                    self.assertEqual(moved_perfect.swap_groups,
                                     base_perfect.swap_groups)
                    np.testing.assert_array_equal(
                        moved_perfect.order,
                        inverse_permutation(self.SIGMA)[base_perfect.order])

    def test_order_is_a_permutation_and_a_valid_inverse(self):
        for index in ROUTE_INDICES:
            view, _trajectory, truth = dev_asset(index)
            for builder, window in (
                    ("aged", repository_window(view, 48, 2)),
                    ("perfect", perfect_window(view, 48, truth[48], 48))):
                with self.subTest(index=index, builder=builder):
                    got = (aged_input(window) if builder == "aged"
                           else perfect_input(window))
                    order = np.asarray(got.order, np.int64)
                    np.testing.assert_array_equal(np.sort(order), np.arange(N_RX))
                    slot = np.empty(N_RX, np.int64)
                    slot[order] = np.arange(N_RX)
                    np.testing.assert_array_equal(order[slot], np.arange(N_RX))
                    # weights follow the same permutation on the Rx axis
                    np.testing.assert_array_equal(
                        got.weights, np.float32(np.asarray(window.weights)[order]))
                    # events[r, j] is the link (order[r], order[j]) of the inputs
                    scale = np.sqrt(TX_POWER / float(window.noise_w))
                    if builder == "aged":
                        for t in range(K):
                            rows = np.asarray(window.rows, np.complex128)
                            y = rows[order][:, order][..., t, :] * scale
                            shapes, traces = packed_gram_batch(y)
                            np.testing.assert_allclose(
                                got.events[..., t, SHAPE], shapes, **F32)
                            np.testing.assert_allclose(
                                got.events[..., t, STRENGTH].astype(np.float64),
                                np.log(traces + EPS), rtol=1e-6, atol=1e-6)
                    else:
                        rows = np.asarray(window.rows, np.complex128)
                        y = rows[..., 0, :][order][:, order] * scale
                        shapes, traces = packed_gram_batch(y)
                        np.testing.assert_allclose(got.events[..., 0, SHAPE],
                                                   shapes, **F32)
                        np.testing.assert_allclose(
                            got.events[..., 0, STRENGTH].astype(np.float64),
                            np.log(traces + EPS), rtol=1e-6, atol=1e-6)

    def test_swap_groups_form_for_a_symmetric_view(self):
        view = symmetric_view()
        view.validate()
        sigma = np.array([3, 0, 7, 2, 1, 6, 5, 4], np.int64)
        moved_view = relabel_view(view, sigma)
        for builder in ("aged", "perfect"):
            with self.subTest(builder=builder):
                if builder == "aged":
                    base = aged_input(repository_window(view, 10, 1))
                    moved = aged_input(repository_window(moved_view, 10, 1))
                else:
                    base = perfect_input(perfect_window(view, 10,
                                                       view.pilot_obs[10], 10))
                    moved = perfect_input(perfect_window(moved_view, 10,
                                                         moved_view.pilot_obs[10], 10))
                self.assertEqual(base.order.tolist(), list(range(N_RX)))
                self.assertEqual(base.swap_groups, ((6, 7),))
                self.assertEqual(moved.swap_groups, base.swap_groups)
                assert_frame_inputs_equal(self, moved, base,
                                          msg=f"{builder} symmetric")
                # slots 0..5 map exactly, the swappable pair maps as a set
                expected = inverse_permutation(sigma)[np.asarray(base.order)]
                np.testing.assert_array_equal(moved.order[:6], expected[:6])
                self.assertEqual(sorted(moved.order[6:].tolist()),
                                 sorted(expected[6:].tolist()))


# ---------------------------------------------------------------------------
# Checklist 8: the panel and its clock.
# ---------------------------------------------------------------------------
class PanelBookkeepingTest(unittest.TestCase):
    """Checklist 8a: exactly the 512 shared (map, route, f) opportunities."""

    def test_panel_returns_512_opportunities(self):
        from d2d_beamforming.simulation import panel as registered_panel

        dev = dev_routes()
        self.assertEqual(dev, sorted(registered_panel("dev").entries))
        self.assertEqual(horizon_panel.diagnostic_leads(), (1, 2, 4, 8))
        self.assertEqual(horizon_panel.diagnostic_leads([2, 8]), (2, 8))
        with self.assertRaises(ValueError):
            horizon_panel.diagnostic_leads([3])
        self.assertEqual(len(dev), 16)
        triples = horizon_panel.panel()
        self.assertEqual(len(triples), 512)
        expected = [(int(m), int(r), int(f), path) for (m, r, path) in dev
                    for f in horizon_panel.SEND_FRAMES]
        self.assertEqual([(m, r, f) for (m, r, f, _p) in triples],
                         [(m, r, f) for (m, r, f, _p) in expected])
        self.assertEqual([p for (*_head, p) in triples],
                         [p for (*_head, p) in expected])
        frames = sorted({f for (_m, _r, f, _p) in triples})
        self.assertEqual(frames, list(range(32, 64)))
        self.assertEqual(int(horizon_panel.FIRST_SEND), 32)
        self.assertEqual(int(horizon_panel.LAST_SEND), 63)
        self.assertEqual(sorted({m for (m, _r, _f, _p) in triples}),
                         sorted({m for (m, _r, _p) in dev}))
        counts = {}
        for (m, r, _f, _p) in triples:
            counts[(m, r)] = counts.get((m, r), 0) + 1
        self.assertEqual(sorted(counts.values()), [32] * 16)
        per_map = {}
        for (m, _r, _f, _p) in triples:
            per_map[m] = per_map.get(m, 0) + 1
        self.assertEqual(sorted(per_map.values()), [64] * 8)


class PanelClockTest(unittest.TestCase):
    """The newest deliverable pilot is the last grid point at or before d - delay."""

    def test_repository_clock_window_semantics(self):
        """Green side: the window the panel must produce (built by the clock)."""
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, trajectory, _truth = dev_asset(index)
            period = np.asarray(view.period, np.int64)
            delay = np.asarray(view.delay, np.int64)
            for lead in LEADS:
                for f in (32, 47, 63):
                    d = f - lead
                    window = repository_window(view, f, lead)
                    with self.subTest(map=map_id, route=route, f=f, lead=lead):
                        self.assertEqual(window.target_frame, f)
                        self.assertEqual(window.decision_frame, d)
                        self.assertEqual(window.lead, lead)
                        self.assertTrue(window.valid.all())
                        for r in range(N_RX):
                            for j in range(N_TX):
                                p, lag = int(period[r, j]), int(delay[r, j])
                                usable = trajectory.usable_samples(r, j, d)
                                # a 5th older observation exists and is not read
                                self.assertGreaterEqual(len(usable), K + 1)
                                self.assertEqual(window.samples[r, j].tolist(),
                                                 usable[-K:][::-1])
                                # newest delivered sample: repository grid clock
                                self.assertEqual(int(window.samples[r, j, 0]),
                                                 ((d - lag) // p) * p)
                                if lead == 1:
                                    # the registered evaluation clock, f = d + 1
                                    self.assertEqual(int(window.samples[r, j, 0]),
                                                     ((f - 1 - lag) // p) * p)
                                for t in range(K):
                                    s = int(window.samples[r, j, t])
                                    self.assertGreaterEqual(s, 0)
                                    self.assertEqual(s % p, 0)
                                    self.assertLessEqual(s + lag, d)
                                    self.assertLess(s, view.n_frames)
                                self.assertGreaterEqual(
                                    int(window.samples[r, j, K - 1]) - p, 0)

    def test_observation_window_matches_the_repository_clock(self):
        """Compare sample indices and pilot rows on real asynchronous routes."""
        problems, opportunities = [], 0
        for index in ROUTE_INDICES:
            map_id, route, _path = dev_routes()[index]
            view, _trajectory, _truth = dev_asset(index)
            for lead in LEADS:
                for f in (32, 47, 63):
                    opportunities += 1
                    label = f"route {map_id}-{route} f={f} lead={lead} (d={f - lead})"
                    reference = repository_window(view, f, lead)
                    try:
                        window = observation_window(view, f, lead, K)
                    except ValueError as exc:
                        problems.append(f"{label}: raised ValueError({exc})")
                        continue
                    bad = []
                    for r in range(N_RX):
                        for j in range(N_TX):
                            if not np.array_equal(window.samples[r, j],
                                                  reference.samples[r, j]):
                                bad.append((r, j, "samples",
                                            window.samples[r, j].tolist(),
                                            reference.samples[r, j].tolist()))
                            if not np.array_equal(window.rows[r, j],
                                                  reference.rows[r, j]):
                                bad.append((r, j, "rows"))
                    if bad:
                        problems.append(f"{label}: {len(bad)} link mismatch(es), "
                                        f"first {bad[0]}")
        self.assertFalse(
            problems,
            "panel.observation_window does not implement the repository causal "
            "clock ((d - delay) // period) * period used by "
            "d2d_inkling.data.usable_samples and "
            "analyze_scheduling_horizon.py\n"
            + "\n".join(problems[:2] + problems[-1:])
            + f"\n{len(problems)} of {opportunities} opportunities failed")

    def test_observation_window_is_correct_when_the_grid_is_trivial(self):
        """Period-one links sample every frame."""
        view = symmetric_view()
        for lead in LEADS:
            f = 12
            window = observation_window(view, f, lead, K)
            reference = repository_window(view, f, lead)
            np.testing.assert_array_equal(window.samples, reference.samples)
            np.testing.assert_array_equal(window.rows, reference.rows)
            np.testing.assert_array_equal(window.valid, reference.valid)
            self.assertEqual(window.target_frame, f)
            self.assertEqual(window.decision_frame, f - lead)
            self.assertEqual(window.lead, lead)

    def test_usable_samples_count_matches_the_repository_history(self):
        unfloored, checked = [], 0
        for index in ROUTE_INDICES:
            view, trajectory, _truth = dev_asset(index)
            for lead in LEADS:
                d = 47 - lead
                for r, j in ((0, 0), (3, 5), (7, 7)):
                    p, lag = int(view.period[r, j]), int(view.delay[r, j])
                    latest, counts = horizon_panel.usable_samples(p, lag, d)
                    usable = trajectory.usable_samples(r, j, d)
                    checked += 1
                    # the number of delivered observations is right ...
                    self.assertEqual(int(counts), len(usable))
                    # ... but the newest sample must lie on the sampling grid
                    expected = ((d - lag) // p) * p
                    if int(latest) != expected:
                        unfloored.append(
                            f"route {dev_routes()[index][0]}-{dev_routes()[index][1]}"
                            f" link ({r}, {j}) lead={lead} d={d}: "
                            f"period={p} delay={lag} -> latest={int(latest)} "
                            f"but the newest delivered grid sample is {expected}")
        self.assertFalse(
            unfloored,
            "panel.usable_samples returns decision - delay instead of the newest "
            "DELIVERED sample on the link's sampling grid "
            "((decision - delay) // period) * period, as "
            "d2d_inkling.data.RouteTrajectory.usable_samples does\n"
            + "\n".join(unfloored[:2])
            + f"\n{len(unfloored)} of {checked} (route, link, lead) checks failed")


# ---------------------------------------------------------------------------
# Checklist 9: aggregation and physical scoring contract.
# ---------------------------------------------------------------------------
class AggregationAndScoringTest(unittest.TestCase):
    """Checklist 9: route-mean-then-equal-map-mean and score_frames."""

    def test_aggregate_route_mean_then_equal_map_mean(self):
        def block(map_id, route, frames):
            return [(map_id, route, f, "unused") for f in frames]

        # map 2000: route 0 -> 1.0, route 1 -> 9.0  => map mean 5.0
        # map 2001: route 0 -> 2.0, route 1 -> 4.0  => map mean 3.0
        # equal map weight -> 4.0, while the plain frame mean is only 3.0
        triples = (block(2000, 0, (32, 33, 34)) + block(2000, 1, (35,))
                   + block(2001, 0, (40, 41)) + block(2001, 1, (50, 51)))
        wsr = np.array([1.0, 1.0, 1.0, 9.0, 2.0, 2.0, 4.0, 4.0])
        self.assertAlmostEqual(float(np.mean(wsr)), 3.0)
        summary = horizon_panel.aggregate(triples, wsr, "unit", extra={"note": "x"})
        self.assertEqual(summary["method"], "unit")
        self.assertEqual(summary["frames"], 8)
        self.assertEqual(summary["routes"], 4)
        self.assertEqual(summary["maps"], 2)
        self.assertEqual(summary["route_wsr"],
                         {"2000-0": 1.0, "2000-1": 9.0,
                          "2001-0": 2.0, "2001-1": 4.0})
        self.assertEqual(summary["map_wsr"], {"2000": 5.0, "2001": 3.0})
        self.assertAlmostEqual(summary["mean_wsr_bit_s_hz"], 4.0)
        self.assertNotAlmostEqual(summary["mean_wsr_bit_s_hz"],
                                  float(np.mean(wsr)))
        self.assertIsNone(summary["lead_frames"])
        self.assertIsNone(summary["lead_ms"])
        self.assertEqual(summary["note"], "x")
        timed = horizon_panel.aggregate(triples, wsr, "unit", lead=4)
        self.assertEqual(timed["lead_frames"], 4)
        self.assertEqual(timed["lead_ms"], 48)
        with self.assertRaises(ValueError):
            horizon_panel.aggregate(triples, wsr[:-1], "bad")

    def test_aggregate_reproduces_route_then_map_means_on_the_real_panel(self):
        triples = horizon_panel.panel()
        wsr = np.arange(len(triples), dtype=np.float64) ** 2
        summary = horizon_panel.aggregate(triples, wsr, "identity")
        self.assertEqual(summary["frames"], 512)
        self.assertEqual(summary["routes"], 16)
        self.assertEqual(summary["maps"], 8)
        by_route, by_map = {}, {}
        for (m, r, _f, _p), value in zip(triples, wsr):
            by_route.setdefault(f"{int(m)}-{int(r)}", []).append(float(value))
            by_map.setdefault(int(m), {}).setdefault(int(r), []).append(float(value))
        route_means = {key: float(np.mean(v)) for key, v in by_route.items()}
        map_means = {str(m): float(np.mean([float(np.mean(v))
                                            for v in routes.values()]))
                     for m, routes in by_map.items()}
        self.assertEqual(summary["route_wsr"], route_means)
        self.assertEqual(summary["map_wsr"], map_means)
        self.assertAlmostEqual(summary["mean_wsr_bit_s_hz"],
                               float(np.mean(list(map_means.values()))))

    def test_score_frames_matches_score_physical(self):
        view, _trajectory, truth = dev_asset(0)
        frames = np.arange(32, 36)
        channel = np.asarray(truth[frames], np.complex128)
        beams = matched_beams(channel)
        np.testing.assert_allclose((np.abs(beams) ** 2).sum(-1), TX_POWER,
                                   rtol=1e-12, atol=0)
        got = horizon_panel.score_frames(channel, beams, view.weights,
                                         view.noise_w)
        rates, want, _power = score_physical(channel, beams,
                                             np.asarray(view.weights, np.float64),
                                             float(view.noise_w))
        np.testing.assert_array_equal(got, np.asarray(want, np.float64))
        self.assertTrue(np.isfinite(got).all())
        self.assertEqual(got.shape, (len(frames),))
        # repository rate convention: |h[r, j] @ W[j]|^2 with h used as a row
        # (no conjugation of the channel), interference plus receiver noise
        np.testing.assert_allclose(
            rates_from(beams, channel, view.weights, view.noise_w), rates,
            rtol=1e-12, atol=0)

    def test_score_frames_rejects_a_wrong_power_beam(self):
        view, _trajectory, truth = dev_asset(0)
        frames = np.arange(32, 34)
        channel = np.asarray(truth[frames], np.complex128)
        beams = matched_beams(channel)
        hot = np.array(beams, copy=True)
        hot[0, 0] *= 2.0                    # per-Tx power 4e-4 W on frame 0 / Tx 0
        with self.assertRaises(AssertionError):
            horizon_panel.score_frames(channel, hot, view.weights, view.noise_w)
        with self.assertRaises(AssertionError):
            horizon_panel.assert_beam(hot[0])
        with self.assertRaises(AssertionError):
            score_physical(channel, hot, np.asarray(view.weights, np.float64),
                           float(view.noise_w))
        cold = np.array(beams, copy=True)
        cold[1, 3] *= 0.5                   # too little power behind Tx 3, frame 1
        with self.assertRaises(AssertionError):
            horizon_panel.score_frames(channel, cold, view.weights, view.noise_w)
        # shape / dtype contract
        with self.assertRaises(ValueError):
            horizon_panel.assert_beam(beams[0][:, :3])
        with self.assertRaises(ValueError):
            horizon_panel.score_frames(channel, beams[:, :, :3], view.weights,
                                       view.noise_w)
        with self.assertRaises(ValueError):
            horizon_panel.score_frames(channel[:-1], beams, view.weights,
                                       view.noise_w)
        horizon_panel.assert_beam(beams[0])   # a legal beam passes


if __name__ == "__main__":
    unittest.main()
