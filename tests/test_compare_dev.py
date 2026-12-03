"""Development replay rejects changed archives and scores the registered opportunities."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from d2d_beamforming.compare_dev import ARCHIVES, MRT, aggregate, compare, direct_mrt, load_record
from d2d_beamforming.simulation import TX_POWER, file_digest


class ReplayTests(unittest.TestCase):
    def test_record_validation_and_frame_alignment(self):
        keys = [(2000, 0, 25), (2000, 0, 26)]
        data = dict(map_id=np.array([2000, 2000], np.int64), route=np.zeros(2, np.int64),
                    send_frame=np.array([26, 25], np.int64), decision_frame=np.array([25, 24], np.int64),
                    fallback=np.zeros(2, np.int64), latency_ms=np.array([np.nan, 8.]),
                    beam=np.zeros((2, 8, 4), np.complex64), wsr=np.array([6., 5.]),
                    first_frame=np.int64(25), last_frame=np.int64(26))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "record.npz"
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_record(path, "0" * 64, keys, 25, 26)
            record = load_record(path, file_digest(path), keys, 25, 26)
            np.testing.assert_array_equal(record["wsr"], [5., 6.])
            for changes, error in [
                (dict(send_frame=np.array([25, 25]), decision_frame=np.array([24, 24])), "Duplicate"),
                (dict(map_id=np.array([2001, 2000])), "foreign"),
                (dict(decision_frame=np.array([25, 25])), "decision frame"),
                (dict(last_frame=np.int64(27)), "interval"),
                (dict(route=data["route"].astype(float)), "dtype or shape"),
                (dict(beam=data["beam"][:, :, :3]), "dtype or shape"),
                (dict(extra=np.zeros(1)), "NPZ fields"),
            ]:
                with self.subTest(error=error):
                    np.savez(path, **(data | changes))
                    with self.assertRaisesRegex(ValueError, error):
                        load_record(path, file_digest(path), keys, 25, 26)

    def test_direct_mrt_obeys_each_links_delay_period_and_row_convention(self):
        obs = np.zeros((10, 8, 8, 4), np.complex128)
        direct = np.arange(8)
        obs[4, direct, direct, :2] = [1, 1j]
        obs[6, direct, direct, 2] = 1
        obs[7:, direct, direct, 3] = 40
        view = SimpleNamespace(pilot_obs=obs, period=np.full((8, 8), 2),
                               delay=np.full((8, 8), 3))
        view.delay[0, 0] = 1
        w = direct_mrt(view, np.array([8]))[0] / np.sqrt(TX_POWER)
        np.testing.assert_allclose(w[0], [0, 0, 1, 0], atol=1e-7)
        np.testing.assert_allclose(w[1:], np.tile(np.array([1, -1j, 0, 0]) / np.sqrt(2), (7, 1)),
                                   atol=1e-7)

    def test_equal_map_aggregation_for_unequal_route_counts(self):
        result = aggregate({(1, 0): 1., (1, 1): 3., (2, 0): 10.})
        self.assertEqual(result["map_wsr"], {"1": 2., "2": 10.})
        self.assertEqual(result["mean_wsr_bit_s_hz"], 6.)

    def test_future_pilots_cannot_affect_mrt_before_feedback_arrives(self):
        obs = np.ones((10, 8, 8, 4), np.complex128)
        view = SimpleNamespace(pilot_obs=obs, period=np.ones((8, 8), int),
                               delay=np.full((8, 8), 2))
        view.delay[0, 0] = 0
        w = direct_mrt(view, np.array([1]))
        # At d=0 only Tx 0 has feedback. Both frame 0 and the last archive row
        # contain nonzero, inaccessible observations for the remaining Tx.
        obs[:, 1:, :, :3] = 11j
        obs[-1] = 42
        np.testing.assert_array_equal(direct_mrt(view, np.array([1])), w)
        np.testing.assert_allclose(w[0, 1:] / np.sqrt(TX_POWER), np.tile([0, 0, 0, 1], (7, 1)))
        np.testing.assert_allclose(w[0, 0] / np.sqrt(TX_POWER), [.5] * 4)

    def test_full_seed_zero_replay_and_archived_timing_coverage(self):
        result = compare()
        self.assertEqual((result["maps"], result["routes"], result["frames"]), (8, 16, 624))
        self.assertEqual(len(result["methods"]), 7)
        for model, run in ARCHIVES:
            method = result["methods"][f"{model}/{run}"]
            self.assertEqual((len(method["map_wsr"]), len(method["route_wsr"])), (8, 16))
            self.assertEqual(method["latency_ms"]["measured_frames"], 0 if model == "inkling" else 64)
            self.assertEqual(method["latency_ms"]["scope"], "none" if model == "inkling" else "leading_frames")
        self.assertAlmostEqual(result["methods"][MRT]["mean_wsr_bit_s_hz"], 9.307604, places=5)

    def test_physical_replay_rejects_wrong_power_or_logged_wsr(self):
        descriptor, digest = next(iter(ARCHIVES.items()))
        for field in ("beam", "wsr"):
            with self.subTest(field=field):
                def corrupt_record(*args):
                    record = load_record(*args)
                    record[field][0] *= 2
                    return record

                with patch.dict(ARCHIVES, {descriptor: digest}, clear=True), patch(
                    "d2d_beamforming.compare_dev.load_record", side_effect=corrupt_record
                ):
                    with self.assertRaises(AssertionError):
                        compare()


if __name__ == "__main__":
    unittest.main()
