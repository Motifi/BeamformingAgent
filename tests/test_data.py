"""Tests for d2d_inkling.data: whitelist, causal clock and event features."""
import math
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import data_path
from d2d_inkling.canonical import apply_order
from d2d_inkling.data import ALLOWED_INPUT_KEYS, RouteTrajectory
from d2d_inkling.schema import (AGE, D_SHAPE, D_STRENGTH, EPS, EVENT_FEATURE_DIM,
                                HAS_PREV, INTERVAL, K_EVENTS, LOG_VAR, N_RX, N_TX,
                                SHAPE, STRENGTH, TX_POWER, VALID)

CORPUS = data_path("data/corpus/map-1000-route-0.npz")
HOLDOUT = data_path("data/holdout/routes/map-9940-route-0.npz")
# Scratch space lives inside the session workspace and is created with plain
# mkdir: the sandbox denies every write into tempfile.mkdtemp directories.
SCRATCH = Path(__file__).resolve().parent


def make_scratch(tag):
    """Unique scratch directory under tests/ for transient npz files."""
    path = SCRATCH / f".scratch-{tag}-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    return path
FORBIDDEN_KEYS = ("tx", "rx", "velocity", "los", "paths", "geometry_sha256",
                  "carrier_hz", "boresight_enu", "axes", "studio_revision",
                  "mitsuba_variant")
UPPER_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

# Direct-link (r == j) sampling clocks of the synthetic toy route. At
# decision frame d = 6 the usable-history lengths are 7, 4, 5, 1, 0, 7, 2, 7.
TOY_DELAY_DIAG = (0, 0, 2, 0, 7, 0, 1, 0)
TOY_PERIOD_DIAG = (1, 2, 1, 7, 1, 1, 3, 1)


def write_toy_route(path):
    """Deterministic toy route: T = 8 frames and unit pilot scaling.

    ``noise_w`` equals ``TX_POWER`` so the unit scaling factor is exactly 1.
    Link (0, 0) carries the hand-computable pilots ``[1 + s, 0.5 * s, 0, 0]``
    (all float32-exact); off-diagonal links sample with period 3, delay 1.
    """
    frames = 8
    delay = np.full((N_RX, N_TX), 1, np.int64)
    period = np.full((N_RX, N_TX), 3, np.int64)
    np.fill_diagonal(delay, TOY_DELAY_DIAG)
    np.fill_diagonal(period, TOY_PERIOD_DIAG)
    pilot = np.zeros((frames, N_RX, N_TX, 4), np.complex64)
    for s in range(frames):
        pilot[s, 0, 0, :] = (1.0 + s, 0.5 * s, 0.0, 0.0)
        for r in range(N_RX):
            for j in range(N_TX):
                if (r, j) != (0, 0):
                    pilot[s, r, j, :] = 0.125 * (8 * r + j + 1) + 0.25j * (s % 4)
    grid = np.arange(N_RX * N_TX, dtype=np.float64).reshape(N_RX, N_TX)
    variance = 2.5e-9 * (1.0 + grid)
    weights = np.arange(8, 0, -1, dtype=np.float32) * 0.5
    time = np.arange(frames) * 0.012
    h = (np.arange(frames * N_RX * N_TX * 4).reshape(frames, N_RX, N_TX, 4)
         * (0.001 - 0.002j)).astype(np.complex64)
    np.savez(path, h=h, pilot_obs=pilot, pilot_variance=variance, delay=delay,
             period=period, weights=weights, time=time,
             noise_w=np.float64(TX_POWER), map_id=np.int64(9999), route=np.int64(3),
             tx=np.zeros((8, 3)))


def packed_shape(gram_row, trace):
    """schema.py SHAPE packing of one 4x4 Hermitian Gram row."""
    out = np.zeros(16, np.float64)
    out[:4] = np.real(np.diag(gram_row)) / (trace + EPS)
    for k, (a, b) in enumerate(UPPER_PAIRS):
        out[4 + 2 * k] = gram_row[a, b].real / (trace + EPS)
        out[5 + 2 * k] = gram_row[a, b].imag / (trace + EPS)
    return out


class UsableSamplesTest(unittest.TestCase):
    def _check_route(self, route, frames, d_values):
        self.assertEqual(route.n_frames, frames)
        delay, period = route.delay, route.period
        for d in d_values:
            for r in range(N_RX):
                for j in range(N_TX):
                    usable = route.usable_samples(r, j, d)
                    p, dl = int(period[r, j]), int(delay[r, j])
                    expected = list(range(0, d - dl + 1, p)) if d - dl >= 0 else []
                    self.assertEqual(usable, expected)
                    for s in usable:
                        self.assertGreaterEqual(s, 0)
                        self.assertEqual(s % p, 0)
                        self.assertLessEqual(s + dl, d)
                    # evaluation.py's frozen causal clock, f = d + 1:
                    # latest = (f - 1 - delay) // period * period
                    latest = ((d + 1) - 1 - dl) // p * p
                    if latest >= 0:
                        self.assertEqual(usable[-1], latest)
                    else:
                        self.assertEqual(usable, [])
                    if d + 1 < frames:
                        self.assertTrue(set(usable) <= set(route.usable_samples(r, j, d + 1)))
        for r in range(N_RX):
            for j in range(N_TX):
                last = route.usable_samples(r, j, frames - 1)
                self.assertLess(last[-1], frames)

    def test_corpus_route(self):
        with RouteTrajectory(CORPUS) as route:
            self._check_route(route, 64, (0, 1, 2, 3, 6, 7, 24, 40, 62))

    def test_holdout_route(self):
        with RouteTrajectory(HOLDOUT) as route:
            self._check_route(route, 144, (0, 2, 6, 24, 100, 142))

    def test_out_of_range_arguments(self):
        with RouteTrajectory(CORPUS) as route:
            for bad in (-1, 64, 1000):
                with self.assertRaises(ValueError):
                    route.usable_samples(0, 0, bad)
            with self.assertRaises(ValueError):
                route.usable_samples(8, 0, 24)
            with self.assertRaises(ValueError):
                route.usable_samples(0, -1, 24)


class ToyRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = make_scratch("toy")
        cls.path = cls.scratch / "toy-route.npz"
        write_toy_route(cls.path)
        cls.route = RouteTrajectory(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.route.close()
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def test_usable_samples(self):
        route = self.route
        self.assertEqual(route.usable_samples(0, 0, 6), list(range(7)))
        self.assertEqual(route.usable_samples(1, 1, 6), [0, 2, 4, 6])
        self.assertEqual(route.usable_samples(2, 2, 6), list(range(5)))
        self.assertEqual(route.usable_samples(3, 3, 6), [0])
        self.assertEqual(route.usable_samples(4, 4, 6), [])
        self.assertEqual(route.usable_samples(6, 6, 6), [0, 3])
        self.assertEqual(route.usable_samples(0, 1, 6), [0, 3])
        self.assertEqual(route.usable_samples(0, 0, 0), [0])
        self.assertEqual(route.usable_samples(2, 2, 0), [])
        self.assertEqual(route.usable_samples(4, 4, 7), [0])

    def test_hand_computed_link00(self):
        """Hand-computed shape/strength/diffs/age/interval for link (0, 0), d=6."""
        raw = self.route.raw_frame_features(6)
        ev = raw.events[0, 0]
        self.assertEqual(raw.valid[0, 0].tolist(), [True] * 4)
        self.assertEqual(raw.has_prev[0, 0].tolist(), [True] * 4)
        self.assertEqual(ev[:, AGE].astype(int).tolist(), [1, 2, 3, 4])   # newest first
        self.assertEqual(ev[:, INTERVAL].astype(int).tolist(), [1, 1, 1, 1])
        np.testing.assert_allclose(ev[0, LOG_VAR], math.log(2.5e-9), rtol=1e-6)
        # slot 0: sample s=6 with y=[7, 3, 0, 0]; previous sample s=5 with y=[6, 2.5, 0, 0]
        expected = np.zeros(EVENT_FEATURE_DIM, np.float64)
        expected[SHAPE] = [49.0 / 58.0, 9.0 / 58.0, 0.0, 0.0, 21.0 / 58.0, 0.0,
                           0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        expected[STRENGTH] = math.log(58.0)
        expected[D_SHAPE] = [49.0 / 58.0 - 36.0 / 42.25, 9.0 / 58.0 - 6.25 / 42.25,
                              0.0, 0.0, 21.0 / 58.0 - 15.0 / 42.25, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        expected[D_STRENGTH] = math.log(58.0) - math.log(42.25)
        expected[INTERVAL] = 1.0
        expected[AGE] = 1.0
        expected[LOG_VAR] = math.log(2.5e-9)
        expected[VALID] = 1.0
        expected[HAS_PREV] = 1.0
        np.testing.assert_allclose(ev[0], expected, rtol=1e-6, atol=1e-9)
        # slot 3 (oldest window entry, sample s=3) is differenced against the
        # 5th most recent usable sample s=2, not against any event slot.
        self.assertEqual(float(ev[3, AGE]), 4.0)
        np.testing.assert_allclose(ev[3, D_STRENGTH], math.log(18.25) - math.log(10.0),
                                  rtol=1e-6, atol=1e-9)

    def test_k_window_and_partial_links(self):
        raw = self.route.raw_frame_features(6)
        # (1, 1): exactly four usable samples -> the oldest slot lacks a previous.
        self.assertEqual(raw.valid[1, 1].tolist(), [True] * 4)
        self.assertEqual(raw.has_prev[1, 1].tolist(), [True, True, True, False])
        self.assertEqual(raw.events[1, 1][:, AGE].astype(int).tolist(), [1, 3, 5, 7])
        self.assertEqual(raw.events[1, 1][:, INTERVAL].astype(int).tolist(), [2, 2, 2, 0])
        self.assertEqual(raw.events[1, 1][3, D_STRENGTH], 0.0)
        self.assertEqual(raw.events[1, 1][3, D_SHAPE].tobytes(),
                          np.zeros(16, np.float32).tobytes())
        # (2, 2): five usable samples -> every slot has a previous observation.
        self.assertEqual(raw.has_prev[2, 2].tolist(), [True] * 4)
        self.assertEqual(raw.events[2, 2][:, AGE].astype(int).tolist(), [3, 4, 5, 6])
        # (3, 3): a single usable sample; the remaining slots are all-zero.
        self.assertEqual(raw.valid[3, 3].tolist(), [True, False, False, False])
        self.assertEqual(raw.has_prev[3, 3].tolist(), [False] * 4)
        self.assertEqual(raw.events[3, 3][0, AGE], 7.0)
        self.assertEqual(raw.events[3, 3][1:].tobytes(),
                          np.zeros((3, EVENT_FEATURE_DIM), np.float32).tobytes())
        # (4, 4): delay exceeds the decision frame -> nothing usable.
        self.assertFalse(raw.observed[4, 4])
        self.assertEqual(raw.events[4, 4].tobytes(),
                         np.zeros((K_EVENTS, EVENT_FEATURE_DIM), np.float32).tobytes())
        self.assertFalse(raw.valid[4, 4].any())
        # (6, 6): two usable samples -> the older slot has no previous.
        self.assertEqual(raw.valid[6, 6].tolist(), [True, True, False, False])
        self.assertEqual(raw.has_prev[6, 6].tolist(), [True, False, False, False])
        self.assertEqual(raw.events[6, 6][:, AGE].astype(int).tolist(), [4, 7, 0, 0])
        self.assertEqual(raw.events[6, 6][1, D_STRENGTH], 0.0)
        # off-diagonal links sample with period 3, delay 1.
        self.assertEqual(raw.has_prev[0, 1].tolist(), [True, False, False, False])
        self.assertEqual(raw.events[0, 1][:, AGE].astype(int).tolist(), [4, 7, 0, 0])

    def test_frame_input_canonical_wiring(self):
        raw = self.route.raw_frame_features(6)
        frame = self.route.frame_input(6)
        # toy weights are already strictly descending -> identity order, no groups
        np.testing.assert_array_equal(frame.order, np.arange(N_RX))
        self.assertEqual(frame.swap_groups, ())
        expect = apply_order(raw.events, raw.valid, raw.has_prev, raw.observed,
                             raw.weights, frame.order)
        self.assertEqual(frame.events.tobytes(), expect[0].tobytes())
        self.assertEqual(frame.valid.tobytes(), expect[1].tobytes())
        self.assertEqual(frame.has_prev.tobytes(), expect[2].tobytes())
        self.assertEqual(frame.observed.tobytes(), expect[3].tobytes())
        self.assertEqual(frame.weights.tobytes(), expect[4].tobytes())

    def test_d0_mixed_observed(self):
        raw = self.route.raw_frame_features(0)
        expected = np.array([True, True, False, True, False, True, False, True])
        self.assertEqual(raw.observed[np.arange(N_RX), np.arange(N_RX)].tolist(),
                          expected.tolist())
        self.assertFalse(raw.observed[~np.eye(N_RX, dtype=bool)].any())
        self.assertEqual(raw.valid[0, 0].tolist(), [True, False, False, False])
        self.assertEqual(raw.events[0, 0][0, AGE], 1.0)
        self.assertEqual(raw.events[0, 0][0, HAS_PREV], 0.0)
        frame = self.route.frame_input(0)
        self.assertEqual(sorted(frame.order.tolist()), list(range(N_RX)))
        np.testing.assert_array_equal(frame.order, np.arange(N_RX))
        self.assertFalse(frame.observed[~np.eye(N_RX, dtype=bool)].any())


class WhitelistInvarianceTest(unittest.TestCase):
    def test_key_whitelist(self):
        self.assertEqual(set(ALLOWED_INPUT_KEYS), {"pilot_obs", "time", "period", "delay",
                                                  "pilot_variance", "weights", "noise_w"})
        self.assertFalse(set(ALLOWED_INPUT_KEYS) & set(FORBIDDEN_KEYS))
        for banned in ("h", "power_w", "map_id", "route"):
            self.assertNotIn(banned, ALLOWED_INPUT_KEYS)

    def test_corruption_outside_allowed_inputs_is_invisible(self):
        """Corrupt h, non-usable pilots and every forbidden field: the policy
        input of decision frame d must stay byte-identical."""
        d = 24
        with RouteTrajectory(CORPUS) as route:
            base = route.frame_input(d)
            frames = route.n_frames
            with np.load(CORPUS, allow_pickle=False) as z:
                data = {key: z[key] for key in z.files}
            pilot = np.array(data["pilot_obs"])
            for r in range(N_RX):
                for j in range(N_TX):
                    keep = set(route.usable_samples(r, j, d))
                    for s in range(frames):
                        if s not in keep:
                            pilot[s, r, j, :] = (s + 1.0) + 1.0j * (8 * r + j)
            data["pilot_obs"] = pilot
            data["h"] = np.array(data["h"]) * 3.0 + (123.0 - 45.0j)
            data["tx"] = np.array(data["tx"]) + 999.0
            data["rx"] = -np.array(data["rx"])
            data["velocity"] = np.array(data["velocity"]) * -2.0
            data["los"] = ~np.array(data["los"])
            data["paths"] = np.array(data["paths"]) + 7
            data["carrier_hz"] = -float(np.asarray(data["carrier_hz"]))
            data["boresight_enu"] = -np.array(data["boresight_enu"])
            data["axes"] = np.array(data["axes"])[::-1].copy()
            for name in ("geometry_sha256", "studio_revision", "mitsuba_variant"):
                data[name] = np.array("corrupted")
        scratch = make_scratch("taint")
        try:
            target = scratch / "corrupted.npz"
            np.savez(target, **data)
            with RouteTrajectory(target) as other:
                tainted = other.frame_input(d)
                self.assertEqual(tainted.events.tobytes(), base.events.tobytes())
                self.assertEqual(tainted.valid.tobytes(), base.valid.tobytes())
                self.assertEqual(tainted.has_prev.tobytes(), base.has_prev.tobytes())
                self.assertEqual(tainted.observed.tobytes(), base.observed.tobytes())
                self.assertEqual(tainted.weights.tobytes(), base.weights.tobytes())
                self.assertEqual(tainted.order.tobytes(), base.order.tobytes())
                self.assertEqual(tainted.swap_groups, base.swap_groups)
                # the corruption itself was real: labels and pilots moved.
                self.assertFalse(np.array_equal(other.true_channel, route.true_channel))
                self.assertFalse(np.array_equal(other.pilot_obs, route.pilot_obs))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class OneObservationOnceTest(unittest.TestCase):
    def test_each_usable_sample_enters_exactly_once(self):
        d = 24
        with RouteTrajectory(CORPUS) as route:
            raw = route.raw_frame_features(d)
            rich = []
            for r in range(N_RX):
                for j in range(N_TX):
                    usable = route.usable_samples(r, j, d)
                    n = len(usable)
                    self.assertEqual(int(raw.valid[r, j].sum()), min(n, K_EVENTS))
                    ages = raw.events[r, j, raw.valid[r, j], AGE].astype(int).tolist()
                    self.assertEqual(sorted(ages), sorted([d + 1 - s for s in usable[-K_EVENTS:]]))
                    if n > K_EVENTS:
                        rich.append((r, j, usable))
            # the spec's ">4 usable samples" case must actually occur here
            self.assertTrue(rich)
            r, j, usable = rich[0]
            self.assertEqual(int(raw.events[r, j, 0, AGE]), d + 1 - usable[-1])
            # the 5th most recent sample never occupies a slot of its own; it
            # only supplies the oldest slot's diff.
            s4, s5 = usable[-4], usable[-5]
            scale = math.sqrt(TX_POWER / route.noise_w)

            def strength_at(s):
                y = route.pilot_obs[s, r, j].astype(np.complex128) * scale
                return math.log(float(np.vdot(y, y).real) + EPS)

            np.testing.assert_allclose(raw.events[r, j, 3, D_STRENGTH],
                                       strength_at(s4) - strength_at(s5), rtol=1e-6, atol=1e-9)
            self.assertNotIn(d + 1 - s5, raw.events[r, j, raw.valid[r, j], AGE].astype(int))


class CompleteMissingTest(unittest.TestCase):
    def test_d0_real_route_fully_unobserved(self):
        with RouteTrajectory(CORPUS) as route:
            self.assertGreaterEqual(int(route.delay.min()), 1)
            raw = route.raw_frame_features(0)
            self.assertFalse(raw.observed.any())
            self.assertFalse(raw.valid.any())
            self.assertFalse(raw.has_prev.any())
            self.assertEqual(raw.events.tobytes(), b"\x00" * raw.events.nbytes)
            frame = route.frame_input(0)      # FrameInput.__post_init__ invariants
            self.assertFalse(frame.observed.any())
            self.assertEqual(frame.events.tobytes(), b"\x00" * frame.events.nbytes)
            # distinct rate weights still order the entities deterministically
            weights = np.asarray(route.weights, np.float64)
            np.testing.assert_array_equal(frame.order, np.argsort(-weights))
            self.assertEqual(frame.swap_groups, ())


class FrameLabelTest(unittest.TestCase):
    def test_label_matches_raw_npz_original_order(self):
        with np.load(CORPUS, allow_pickle=False) as z:
            h, noise = z["h"], float(z["noise_w"])
            weights = z["weights"]
        with RouteTrajectory(CORPUS) as route:
            self.assertEqual(route.map_id, 1000)
            self.assertEqual(route.route, 0)
            label = route.frame_label(25)
            self.assertEqual(label.h.tobytes(), h[25].tobytes())
            self.assertEqual(label.noise_w, noise)
            self.assertEqual(label.weights.tobytes(), weights.tobytes())
            self.assertEqual(route.true_channel.shape, (64, N_RX, N_TX, 4))
            for bad in (-1, 64, 1000):
                with self.assertRaises(ValueError):
                    route.frame_label(bad)


class RealFeatureSpotCheck(unittest.TestCase):
    def test_link00_matches_independent_computation(self):
        d = 24
        with RouteTrajectory(CORPUS) as route:
            raw = route.raw_frame_features(d)
            usable = route.usable_samples(0, 0, d)
        with np.load(CORPUS, allow_pickle=False) as z:
            pilot = z["pilot_obs"].astype(np.complex128)
            delay, period = int(z["delay"][0, 0]), int(z["period"][0, 0])
            var, noise = float(z["pilot_variance"][0, 0]), float(z["noise_w"])
        # the newest usable sample matches evaluation.py's frozen clock
        self.assertEqual(usable[-1], ((d + 1) - 1 - delay) // period * period)
        s_new, s_prev = usable[-1], usable[-2]
        scale = math.sqrt(TX_POWER / noise)

        def obs(s):
            return pilot[s, 0, 0] * scale

        def gram(y):
            return np.conj(y)[:, None] * y[None, :]

        q_new, q_prev = gram(obs(s_new)), gram(obs(s_prev))
        tr_new = float(np.trace(q_new).real)
        tr_prev = float(np.trace(q_prev).real)
        expected = np.zeros(EVENT_FEATURE_DIM, np.float64)
        expected[SHAPE] = packed_shape(q_new, tr_new)
        expected[STRENGTH] = np.log(tr_new + EPS)
        expected[D_SHAPE] = packed_shape(q_new, tr_new) - packed_shape(q_prev, tr_prev)
        expected[D_STRENGTH] = np.log(tr_new + EPS) - np.log(tr_prev + EPS)
        expected[INTERVAL] = s_new - s_prev
        expected[AGE] = (d + 1) - s_new
        expected[LOG_VAR] = np.log(var)
        expected[VALID] = 1.0
        expected[HAS_PREV] = 1.0
        np.testing.assert_allclose(raw.events[0, 0, 0], expected, rtol=1e-6, atol=1e-9)


class FrameInputInvariantTest(unittest.TestCase):
    def test_real_routes_d24_d40_d62(self):
        for path in (CORPUS, HOLDOUT):
            with RouteTrajectory(path) as route:
                weights = np.array(route.weights)
                variance = route.pilot_variance
                for d in (24, 40, 62):
                    raw = route.raw_frame_features(d)
                    frame = route.frame_input(d)     # FrameInput.__post_init__ asserts
                    order = frame.order
                    self.assertEqual(sorted(order.tolist()), list(range(N_RX)))
                    self.assertEqual(frame.weights.tobytes(), weights[order].tobytes())
                    expect = apply_order(raw.events, raw.valid, raw.has_prev, raw.observed,
                                         raw.weights, order)
                    for got, want in zip((frame.events, frame.valid, frame.has_prev,
                                          frame.observed, frame.weights), expect):
                        self.assertEqual(got.tobytes(), want.tobytes())
                    # causal sanity on every valid slot
                    ages = frame.events[..., AGE]
                    self.assertTrue(((ages >= 1) & (ages <= d + 1))[frame.valid].all())
                    # distinct weights on these routes -> pure weight order, no groups
                    np.testing.assert_array_equal(order, np.argsort(-weights.astype(np.float64)))
                    self.assertEqual(frame.swap_groups, ())
                    for r in range(N_RX):
                        for j in range(N_TX):
                            np.testing.assert_allclose(
                                frame.events[r, j, 0, LOG_VAR],
                                np.log(variance[order[r], order[j]]), rtol=1e-6)


class LazyArchiveTest(unittest.TestCase):
    def test_close_and_reopen(self):
        route = RouteTrajectory(CORPUS)
        try:
            self.assertIsNone(route._npz)          # np.load deferred until first read
            self.assertEqual(route.n_frames, 64)
            self.assertIsNotNone(route._npz)
            route.close()
            frame = route.frame_input(24)          # cached arrays survive close()
            self.assertEqual(sorted(frame.order.tolist()), list(range(N_RX)))
            route.close()
        finally:
            route.close()
        fresh = RouteTrajectory(CORPUS)
        try:
            fresh.close()                          # close before any read
            self.assertEqual(fresh.map_id, 1000)    # reopens on demand
            self.assertIsNotNone(fresh._npz)
        finally:
            fresh.close()


if __name__ == "__main__":
    unittest.main()
