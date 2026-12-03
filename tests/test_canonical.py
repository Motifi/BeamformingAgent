"""Tests for d2d_inkling.canonical: equivariance, tie-breaks and swap groups."""
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import data_path
from d2d_inkling.canonical import apply_order, compute_canonical_order
from d2d_inkling.data import RouteTrajectory
from d2d_inkling.schema import (D_STRENGTH, EVENT_FEATURE_DIM, K_EVENTS, N_RX,
                                STRENGTH, VALID)

CORPUS = data_path("data/corpus/map-1000-route-0.npz")
# Scratch space lives inside the session workspace and is created with plain
# mkdir: the sandbox denies every write into tempfile.mkdtemp directories.
SCRATCH = Path(__file__).resolve().parent


def make_scratch(tag):
    """Unique scratch directory under tests/ for transient npz files."""
    path = SCRATCH / f".scratch-{tag}-{uuid.uuid4().hex[:8]}"
    path.mkdir()
    return path


def empty_frame():
    """All-zero event arrays with no observation anywhere."""
    events = np.zeros((N_RX, N_RX, K_EVENTS, EVENT_FEATURE_DIM), np.float32)
    valid = np.zeros((N_RX, N_RX, K_EVENTS), bool)
    has_prev = np.zeros((N_RX, N_RX, K_EVENTS), bool)
    observed = np.zeros((N_RX, N_RX), bool)
    return events, valid, has_prev, observed


def relabel(arr, sigma):
    """Joint relabeling: new index i carries old index sigma[i]'s data."""
    return np.ascontiguousarray(arr[sigma][:, sigma])


def relabelled(events, valid, has_prev, observed, weights, sigma):
    return (relabel(events, sigma), relabel(valid, sigma), relabel(has_prev, sigma),
            relabel(observed, sigma), np.ascontiguousarray(np.asarray(weights)[sigma]))


def inverse(sigma):
    inv = np.empty(N_RX, np.int64)
    inv[sigma] = np.arange(N_RX)
    return inv


def canonical_arrays(weights, events, valid, has_prev, observed):
    order, groups = compute_canonical_order(weights, events, valid, has_prev, observed)
    arrays = apply_order(events, valid, has_prev, observed, weights, order)
    return order, groups, arrays


class EquivarianceRealRouteTest(unittest.TestCase):
    def test_random_relabelings_corpus_frames(self):
        rng = np.random.default_rng(11)
        with RouteTrajectory(CORPUS) as route:
            for d in (24, 40, 62):
                raw = route.raw_frame_features(d)
                order, groups, base = canonical_arrays(
                    raw.weights, raw.events, raw.valid, raw.has_prev, raw.observed)
                self.assertEqual(groups, ())     # distinct weights on this route
                for _ in range(5):
                    sigma = rng.permutation(N_RX)
                    inputs = relabelled(raw.events, raw.valid, raw.has_prev,
                                        raw.observed, raw.weights, sigma)
                    order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
                    for got, want in zip(moved, base):
                        self.assertEqual(got.tobytes(), want.tobytes())
                    self.assertEqual(groups2, ())
                    np.testing.assert_array_equal(order2, inverse(sigma)[order])


class EquivarianceRouteFileTest(unittest.TestCase):
    def test_relabelled_route_npz_matches(self):
        """End-to-end: relabeling the stored route reproduces the same FrameInput."""
        d = 24
        sigma = np.array([5, 0, 7, 2, 1, 6, 3, 4])
        with RouteTrajectory(CORPUS) as route:
            base = route.frame_input(d)
            with np.load(CORPUS, allow_pickle=False) as z:
                data = {key: z[key] for key in z.files}
        for key in ("pilot_obs", "h"):
            data[key] = np.ascontiguousarray(data[key][:, sigma][:, :, sigma])
        for key in ("pilot_variance", "delay", "period"):
            data[key] = relabel(data[key], sigma)
        data["weights"] = np.ascontiguousarray(data["weights"][sigma])
        scratch = make_scratch("relabel")
        try:
            target = scratch / "relabeled.npz"
            np.savez(target, **data)
            with RouteTrajectory(target) as other:
                same = other.frame_input(d)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        self.assertEqual(same.events.tobytes(), base.events.tobytes())
        self.assertEqual(same.valid.tobytes(), base.valid.tobytes())
        self.assertEqual(same.has_prev.tobytes(), base.has_prev.tobytes())
        self.assertEqual(same.observed.tobytes(), base.observed.tobytes())
        self.assertEqual(same.weights.tobytes(), base.weights.tobytes())
        self.assertEqual(same.swap_groups, base.swap_groups)
        np.testing.assert_array_equal(same.order, inverse(sigma)[base.order])


class UnequalWeightsTest(unittest.TestCase):
    def test_pure_weight_order(self):
        events, valid, has_prev, observed = empty_frame()
        weights = np.array([0.5, 2.0, 1.0, 4.0, 3.0, 1.5, 2.5, 0.0], np.float32)
        order, groups, base = canonical_arrays(weights, events, valid, has_prev, observed)
        np.testing.assert_array_equal(order, np.argsort(-weights.astype(np.float64)))
        self.assertEqual(groups, ())
        sigma = np.array([7, 6, 5, 4, 3, 2, 1, 0])
        inputs = relabelled(events, valid, has_prev, observed, weights, sigma)
        order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
        for got, want in zip(moved, base):
            self.assertEqual(got.tobytes(), want.tobytes())
        np.testing.assert_array_equal(order2, inverse(sigma)[order])
        self.assertEqual(groups2, ())


class TiedWeightsTest(unittest.TestCase):
    def _direct_observation(self, events, valid, observed, r, j, strength, first):
        events[r, j, 0, VALID] = 1.0
        events[r, j, 0, STRENGTH] = strength
        events[r, j, 0, 0] = first
        valid[r, j, 0] = True
        observed[r, j] = True

    def test_distinct_direct_histories_deterministic_order(self):
        """Equal weights, different direct histories: no swap groups, stable order."""
        events, valid, has_prev, observed = empty_frame()
        for o in range(N_RX):
            self._direct_observation(events, valid, observed, o, o, 20.0 - 2.0 * o, 0.1 * o)
        for r in range(N_RX):
            for j in range(N_RX):
                if r != j and (r + j) % 3 == 0:
                    self._direct_observation(events, valid, observed, r, j,
                                              1.0 + 0.25 * ((3 * r + j) % 7), 0.02 * r + 0.01 * j)
        weights = np.ones(N_RX, np.float32)
        first, groups, base = canonical_arrays(weights, events, valid, has_prev, observed)
        np.testing.assert_array_equal(first, np.arange(N_RX))   # strength descending
        self.assertEqual(groups, ())
        again = compute_canonical_order(weights, events, valid, has_prev, observed)
        np.testing.assert_array_equal(again[0], first)
        self.assertEqual(again[1], ())
        rng = np.random.default_rng(6)
        for _ in range(5):
            sigma = rng.permutation(N_RX)
            inputs = relabelled(events, valid, has_prev, observed, weights, sigma)
            order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
            for got, want in zip(moved, base):
                self.assertEqual(got.tobytes(), want.tobytes())
            self.assertEqual(groups2, ())
            np.testing.assert_array_equal(order2, inverse(sigma)[first])

    def test_count_breaks_strength_ties(self):
        """Equal newest direct strength: more usable direct observations first."""
        events, valid, has_prev, observed = empty_frame()
        counts = [4, 3, 2, 1, 1, 1, 1, 1]
        for o in range(N_RX):
            for t in range(counts[o]):
                events[o, o, t, VALID] = 1.0
                if t == 0:
                    events[o, o, 0, STRENGTH] = 7.0
                    events[o, o, 0, 0] = 0.1 * (o + 1)
                valid[o, o, t] = True
                has_prev[o, o, t] = t > 0
            observed[o, o] = True
        weights = np.ones(N_RX, np.float32)
        order, groups = compute_canonical_order(weights, events, valid, has_prev, observed)
        expected = sorted(range(N_RX),
                          key=lambda o: (-counts[o], events[o, o].tobytes()))
        np.testing.assert_array_equal(order, np.array(expected, np.int64))
        self.assertEqual(groups, ())

    def test_bytes_break_strength_and_count_ties(self):
        """Equal strength and count: direct event bytes decide deterministically."""
        events, valid, has_prev, observed = empty_frame()
        for o in range(N_RX):
            self._direct_observation(events, valid, observed, o, o, 7.0, 0.1 * (o + 1))
        weights = np.ones(N_RX, np.float32)
        order, groups = compute_canonical_order(weights, events, valid, has_prev, observed)
        expected = sorted(range(N_RX), key=lambda o: events[o, o].tobytes())
        np.testing.assert_array_equal(order, np.array(expected, np.int64))
        self.assertEqual(groups, ())


class SwapGroupTest(unittest.TestCase):
    def _block(self, strength, first):
        block = np.zeros((K_EVENTS, EVENT_FEATURE_DIM), np.float32)
        block[0, VALID] = 1.0
        block[0, STRENGTH] = strength
        block[0, 0] = first
        return block

    def _place(self, events, valid, observed, r, j, block):
        events[r, j] = block
        valid[r, j, 0] = True
        observed[r, j] = True

    def test_fully_identical_links_single_group_of_eight(self):
        """All-equal weights and fully identical link inputs: one swap group of 8,
        canonical arrays equal regardless of the input relabeling."""
        events, valid, has_prev, observed = empty_frame()
        block = self._block(3.0, 0.5)
        block[1, VALID] = 1.0
        block[1, STRENGTH] = 2.0
        block[1, D_STRENGTH] = 1.0
        for r in range(N_RX):
            for j in range(N_RX):
                self._place(events, valid, observed, r, j, block)
                has_prev[r, j, 1] = True
        weights = np.full(N_RX, 2.0, np.float32)
        order, groups, base = canonical_arrays(weights, events, valid, has_prev, observed)
        self.assertEqual(groups, (tuple(range(N_RX)),))
        self.assertEqual(sorted(order.tolist()), list(range(N_RX)))
        rng = np.random.default_rng(7)
        for sigma in (rng.permutation(N_RX), np.arange(N_RX)[::-1]):
            inputs = relabelled(events, valid, has_prev, observed, weights, sigma)
            order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
            for got, want in zip(moved, base):
                self.assertEqual(got.tobytes(), want.tobytes())
            self.assertEqual(groups2, (tuple(range(N_RX)),))

    def test_two_identical_entities_one_group_of_two(self):
        """Two identical entities among six distinct: exactly one group of size 2."""
        events, valid, has_prev, observed = empty_frame()
        for o in range(6):
            self._place(events, valid, observed, o, o, self._block(100.0 - 10.0 * o, 0.1 * o))
        for j in range(6):
            for r in (6, 7):
                self._place(events, valid, observed, r, j, self._block(9.0 + j, 0.01 * j))
        for r in range(6):
            for j in (6, 7):
                self._place(events, valid, observed, r, j, self._block(8.0 + r, 0.02 * r))
        self._place(events, valid, observed, 6, 6, self._block(25.0, 0.3))
        self._place(events, valid, observed, 7, 7, self._block(25.0, 0.3))
        self._place(events, valid, observed, 6, 7, self._block(4.0, 0.4))
        self._place(events, valid, observed, 7, 6, self._block(4.0, 0.4))
        weights = np.ones(N_RX, np.float32)
        order, groups, base = canonical_arrays(weights, events, valid, has_prev, observed)
        self.assertEqual(order.tolist(), list(range(N_RX)))
        self.assertEqual(groups, ((6, 7),))
        rng = np.random.default_rng(8)
        for _ in range(4):
            sigma = rng.permutation(N_RX)
            inputs = relabelled(events, valid, has_prev, observed, weights, sigma)
            order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
            for got, want in zip(moved, base):
                self.assertEqual(got.tobytes(), want.tobytes())
            self.assertEqual(groups2, ((6, 7),))
            # slots 0..5 map exactly; the swappable pair maps as a set
            inv = inverse(sigma)
            np.testing.assert_array_equal(order2[:6], inv[order[:6]])
            self.assertEqual(sorted(order2[6:].tolist()), sorted(inv[order[6:]].tolist()))

    def test_identical_refinement_keys_but_not_swappable(self):
        """Identical key3 multiset keys do NOT imply swappability: the rows differ
        position-wise, so no swap group forms and the order stays deterministic."""
        events, valid, has_prev, observed = empty_frame()
        # entities 0 and 1: identical direct histories, mutual link symmetric,
        # but their rows/columns towards 2 and 3 are cross-swapped.
        for o in (0, 1):
            self._place(events, valid, observed, o, o, self._block(5.0, 0.7))
        self._place(events, valid, observed, 0, 1, self._block(4.0, 0.8))
        self._place(events, valid, observed, 1, 0, self._block(4.0, 0.8))
        block_a, block_b = self._block(3.0, 0.9), self._block(2.0, 1.1)
        block_c, block_d = self._block(1.5, 1.2), self._block(1.2, 1.3)
        self._place(events, valid, observed, 0, 2, block_a)
        self._place(events, valid, observed, 0, 3, block_b)
        self._place(events, valid, observed, 1, 2, block_b)
        self._place(events, valid, observed, 1, 3, block_a)
        self._place(events, valid, observed, 2, 0, block_c)
        self._place(events, valid, observed, 3, 0, block_d)
        self._place(events, valid, observed, 2, 1, block_d)
        self._place(events, valid, observed, 3, 1, block_c)
        for j in range(4, N_RX):        # identical rows of 0 and 1 towards 4..7
            block = self._block(1.0 + 0.1 * j, 0.05 * j)
            self._place(events, valid, observed, 0, j, block)
            self._place(events, valid, observed, 1, j, block)
        for r in range(4, N_RX):        # identical columns of 0 and 1 from 4..7
            block = self._block(0.9 + 0.1 * r, 0.06 * r)
            self._place(events, valid, observed, r, 0, block)
            self._place(events, valid, observed, r, 1, block)
        weights = np.ones(N_RX, np.float32)
        first, groups = compute_canonical_order(weights, events, valid, has_prev, observed)
        self.assertEqual(groups, ())
        self.assertEqual(first[:2].tolist(), [0, 1])       # deterministic stable tie order
        again = compute_canonical_order(weights, events, valid, has_prev, observed)
        np.testing.assert_array_equal(again[0], first)
        self.assertEqual(again[1], ())

    def test_zero_events_with_weight_ties_form_groups(self):
        """All-zero events with tied weights: the tied entities are jointly
        swappable and form groups; distinct weights still order deterministically."""
        events, valid, has_prev, observed = empty_frame()
        weights = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0, 7.0, 8.0], np.float32)
        order, groups, base = canonical_arrays(weights, events, valid, has_prev, observed)
        self.assertEqual(order.tolist(), [7, 6, 4, 5, 3, 1, 2, 0])
        self.assertEqual(groups, ((2, 3), (5, 6)))
        sigma = np.array([3, 1, 4, 7, 0, 6, 5, 2])
        inputs = relabelled(events, valid, has_prev, observed, weights, sigma)
        order2, groups2, moved = canonical_arrays(inputs[4], *inputs[:4])
        for got, want in zip(moved, base):
            self.assertEqual(got.tobytes(), want.tobytes())
        self.assertEqual(groups2, ((2, 3), (5, 6)))


class ApplyOrderTest(unittest.TestCase):
    def test_apply_order_permutes_both_axes(self):
        events, valid, has_prev, observed = empty_frame()
        for r in range(N_RX):
            for j in range(N_RX):
                events[r, j, 0, 0] = 100.0 * r + j
                valid[r, j, 0] = (r + j) % 2 == 0
                has_prev[r, j, 0] = r == j
                observed[r, j] = (r * j) % 3 == 0
        weights = np.arange(N_RX, dtype=np.float32)
        order = np.array([2, 0, 1, 3, 4, 5, 6, 7], np.int64)
        out = apply_order(events, valid, has_prev, observed, weights, order)
        for i in range(N_RX):
            self.assertEqual(out[4][i], weights[order[i]])
            for j in range(N_RX):
                self.assertEqual(out[0][i, j, 0, 0], 100.0 * order[i] + order[j])
                self.assertEqual(out[1][i, j, 0], valid[order[i], order[j], 0])
                self.assertEqual(out[2][i, j, 0], has_prev[order[i], order[j], 0])
                self.assertEqual(out[3][i, j], observed[order[i], order[j]])


if __name__ == "__main__":
    unittest.main()
