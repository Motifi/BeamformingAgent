import unittest

import numpy as np

from d2d_beamforming.sync_csi import sync_history


class SynchronousCSITests(unittest.TestCase):
    def test_raw_history_matches_a_live_caller_with_no_future_available(self):
        rng = np.random.default_rng(91)
        shape = (8, 8, 8, 4)
        h = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
        for arm, n in (("main", 4), ("one_snapshot_control", 1)):
            expected = h[2:6].copy()[-n:]
            observed = sync_history(h, 6, arm=arm)
            np.testing.assert_array_equal(observed, expected)
            np.testing.assert_array_equal(sync_history(h[:6], 6, arm=arm), expected)
            self.assertFalse(np.shares_memory(observed, h))
            self.assertFalse(observed.flags.writeable)
            changed = h.copy()
            changed[:6-n] = 1j
            changed[6:] = -2j
            np.testing.assert_array_equal(sync_history(changed, 6, arm=arm), expected)

    def test_incomplete_or_malformed_inputs_are_rejected(self):
        h = np.ones((6, 8, 8, 4), dtype=np.complex64)
        for f in (3, 7):
            with self.assertRaises(ValueError):
                sync_history(h, f)
        with self.assertRaises(ValueError):
            sync_history(h.real, 4)
        with self.assertRaises(ValueError):
            sync_history(h[..., :3], 4)
        with self.assertRaises(ValueError):
            sync_history(h, 4, arm="future")
