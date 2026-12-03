"""Regression checks for the shared physical clock, per-frame noise and panels."""
import unittest

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import TX_POWER, latest_pilots, panel


class SimulationTests(unittest.TestCase):
    def test_registered_panel_sizes_and_disjoint_geometry(self):
        seen = set()
        for name, total in (("train", 12480), ("dev", 624), ("holdout", 1428)):
            cohort = panel(name)
            self.assertEqual(cohort.scored_frames, total)
            self.assertFalse(seen.intersection(cohort.geometry_hashes))
            seen.update(cohort.geometry_hashes)

    def test_latest_pilot_uses_inclusive_per_link_delivery(self):
        period = np.full((8, 8), 3)
        delay = np.full((8, 8), 2)
        delay[2, 1] = 1
        latest = latest_pilots(np.arange(6), period, delay)
        np.testing.assert_array_equal(latest[:, 0, 0], [-1, -1, 0, 0, 0, 3])
        np.testing.assert_array_equal(latest[:, 2, 1], [-1, 0, 0, 0, 3, 3])

    def test_per_frame_noise_when_batch_size_equals_receiver_count(self):
        h = np.zeros((8, 8, 8, 4), np.complex128)
        h[:, np.arange(8), np.arange(8), 0] = 1j
        w = np.zeros((8, 8, 4), np.complex128)
        w[:, :, 0] = np.sqrt(TX_POWER)
        noise = TX_POWER * np.arange(1, 9)
        rates, _, _ = score_physical(h, w, np.ones(8), noise)
        want = np.broadcast_to(np.log2(1 + TX_POWER / noise)[:, None], rates.shape)
        np.testing.assert_allclose(rates, want)
