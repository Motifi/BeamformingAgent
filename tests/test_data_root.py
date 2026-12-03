"""Selection and use of the physical storage location for registered datasets."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from d2d_beamforming import simulation
from d2d_beamforming.evaluation import verified_file
from d2d_horizon.panel import RouteView, load_truth
from d2d_inkling.data import RouteTrajectory


class DatasetRootTests(unittest.TestCase):
    def test_root_precedence_and_unregistered_paths(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ):
            os.environ.pop("BEAMFORMING_DATA_ROOT", None)
            repo = Path(temporary) / "checkout"
            (repo / ".research").mkdir(parents=True)
            with patch.object(simulation, "ROOT", repo):
                self.assertEqual(simulation.dataset_root(), repo / "data")
                local = Path(temporary) / "local-storage"
                (repo / ".research/data-root.txt").write_text(str(local), encoding="utf-8")
                self.assertEqual(simulation.data_path("data/train.npz"), local / "train.npz")
                override = Path(temporary) / "override-storage"
                os.environ["BEAMFORMING_DATA_ROOT"] = str(override)
                self.assertEqual(simulation.data_path(repo / "data/train.npz"), override / "train.npz")
                self.assertEqual(simulation.data_path(local / "train.npz"), local / "train.npz")
                self.assertEqual(simulation.data_path(repo / "results/archive.npz"), repo / "results/archive.npz")
                self.assertEqual(simulation.data_path("relative/fixture.npz"), Path("relative/fixture.npz"))
                (repo / "data").mkdir()
                (repo / "data/old.npz").touch()
                with self.assertRaises(FileNotFoundError):
                    simulation.data_path("data/old.npz").read_bytes()

    def test_historical_readers_open_relocated_archive(self):
        logical = "data/corpus/storage-test.npz"
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, BEAMFORMING_DATA_ROOT=temporary):
            target = Path(temporary) / "corpus/storage-test.npz"
            target.parent.mkdir()
            h = np.full((2, 8, 8, 4), 1j, dtype=np.complex64)
            np.savez(target, h=h, pilot_obs=h, map_id=1, route=2,
                     time=simulation.FRAME_SECONDS * np.arange(2), power_w=simulation.TX_POWER,
                     period=np.ones((8, 8), dtype=int), delay=np.ones((8, 8), dtype=int),
                     noise_w=1e-14, pilot_variance=np.ones((8, 8)), weights=np.ones(8))
            digest = simulation.file_digest(target)
            cohort = simulation.Panel("test", 1, 1, simulation.FRAME_SECONDS, ((1, 2, logical),),
                                      (digest,), ("geometry",))
            self.assertEqual(cohort.verified_entries(), cohort.entries)
            for key in ("channel", "beam", "posterior"):
                self.assertEqual(verified_file({"map": 1, key: logical, key + "_sha256": digest}, key), target)
            with RouteTrajectory(simulation.ROOT / logical) as trajectory:
                self.assertEqual(trajectory.path, target)
                np.testing.assert_array_equal(trajectory.true_channel, h)
            np.testing.assert_array_equal(RouteView.load(logical).pilot_obs, h)
            np.testing.assert_array_equal(load_truth(logical), h)
