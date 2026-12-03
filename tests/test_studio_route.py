"""Lightweight contracts for Studio routes; no radio solver is required here."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.generate_studio_route import DT, channel_quality, demo, pilot_data, save_new, trajectory
from d2d_beamforming.simulation import data_path, latest_pilots


class StudioRouteTests(unittest.TestCase):
    def test_time_grid_and_ordered_positions(self):
        request, time, rx, _ = demo(64)
        self.assertEqual(request["maxDepth"], 2)
        self.assertTrue(all(d["antennaArraySize"] == [4, 1] for d in request["txs"]))
        self.assertEqual(request["options"]["pathSamplesPerSource"], 60000)
        _, restored, _ = trajectory(dict(time=time.tolist(), rx=rx.tolist()))
        np.testing.assert_array_equal(restored, rx)
        self.assertLess(rx[25, 0, 1], 0)
        self.assertGreater(rx[63, 0, 1], 0)
        with self.assertRaises(ValueError):
            trajectory(dict(time=time + DT, rx=rx))
        with self.assertRaises(ValueError):
            trajectory(dict(time=time, rx=rx[:, :7]))

    def test_pilot_history_does_not_depend_on_future_channel(self):
        h = np.zeros((26, 8, 8, 4), np.complex64)
        base = pilot_data(h, seed=4, map_id=30000, route=0)
        h[-1] = 8j
        modified = pilot_data(h, seed=4, map_id=30000, route=0)
        np.testing.assert_array_equal(modified["pilot_obs"][:25], base["pilot_obs"][:25])
        newest = latest_pilots(24, base["period"], base["delay"])
        self.assertTrue(np.all(newest + base["delay"] <= 24))
        np.testing.assert_array_equal(newest % base["period"], 0)
        sample_power = np.mean(np.abs(base["pilot_obs"])**2 /
                               base["pilot_variance"][None, :, :, None])
        self.assertLess(abs(sample_power - 1), .07)

    def test_save_refuses_to_replace_existing_route(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.npz"
            save_new(path, dict(x=np.array([1])))
            with self.assertRaises(FileExistsError):
                save_new(path, dict(x=np.array([2])))
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["x"], [1])

    def test_pilot_and_feedback_replay_matches_archived_development_route(self):
        with np.load(data_path("data/corpus/map-2000-route-0.npz"), allow_pickle=False) as old:
            replay = pilot_data(old["h"], 301, int(old["map_id"]), int(old["route"]))
            for key, value in replay.items():
                np.testing.assert_array_equal(value, old[key], err_msg=key)

    def test_coverage_holes_and_stationary_frames_are_counted(self):
        h = np.zeros((3, 8, 8, 4), dtype=np.complex64)
        with self.assertRaises(ValueError):
            channel_quality(h)
        h[:2, 0, 0, 0] = 1j
        self.assertEqual(channel_quality(h), dict(duplicate_frames=1, zero_link_frames=190, zero_frames=1))
        h[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            channel_quality(h)
