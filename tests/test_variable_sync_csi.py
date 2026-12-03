import unittest

import numpy as np

from d2d_history.data import HISTORY_LENGTHS, history, load_routes


class VariableHistoryTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(27 * 8 * 8 * 4).reshape((27, 8, 8, 4))
        self.h = x + 1j * x[::-1]

    def test_full_complex_input_and_cutoff(self):
        for k in HISTORY_LENGTHS:
            with self.subTest(k=k):
                expected = self.h[25-k:25].copy()
                observed = history(self.h, 25, k)
                np.testing.assert_array_equal(observed, expected)
                self.assertFalse(np.shares_memory(self.h, observed))
                self.assertFalse(observed.flags.writeable)
                altered = self.h.copy()
                altered[25:] = np.nan
                altered[:25-k] = np.nan
                np.testing.assert_array_equal(history(altered, 25, k), expected)
                np.testing.assert_array_equal(history(self.h[:25].copy(), 25, k), expected)

    def test_invalid_or_incomplete_history(self):
        for frame, k in ((0, 1), (15, 16), (28, 4), (25, 0), (25, 3)):
            with self.assertRaises(ValueError):
                history(self.h, frame, k)
        for malformed in (self.h.real, self.h[..., 1:], self.h[:, :4]):
            with self.assertRaises(ValueError):
                history(malformed, 25, 8)
        with self.assertRaises(ValueError):
            load_routes("holdout")
