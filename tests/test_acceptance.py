"""End-to-end acceptance checks for the Inkling beamforming policy (CPU stub backbone).

Covers the delivery checklist:
  * future ground truth and undelivered pilots do not change the deterministic W;
  * joint Rx/Tx renumbering gives the inverse-permuted W (insufficient window,
    complete missing, equal weights and true symmetry);
  * per-Tx power, shapes, complex dtype, axis order and the send-frame index;
  * the differentiable WSR matches d2d_beamforming.metrics.score_physical;
  * tokenizer, solver and (when present) adapters receive finite gradients;
  * save-then-load reproduces identical beams.
Run:  python -m unittest tests.test_acceptance -v
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import data_path, panel
from d2d_inkling.backbone import BackboneStub
from d2d_inkling.data import RouteTrajectory
from d2d_inkling.model import InklingBeamformer, load_checkpoint, save_checkpoint
from d2d_inkling.schema import ModelConfig, TrainConfig
from d2d_inkling.score import score_panel
from d2d_inkling.train import nested_train_maps, train
from d2d_inkling.wsr import wsr_terms

ROOT = Path(__file__).resolve().parent.parent
ROUTE = data_path("data/corpus/map-1000-route-0.npz")
SEED = 1234


def make_model(seed: int = SEED) -> InklingBeamformer:
    torch.manual_seed(seed)
    model = InklingBeamformer(ModelConfig(), BackboneStub())
    model.eval()
    return model


def corrupt_copy(path: Path, target: Path, d: int) -> Path:
    """Copy a route npz, corrupting TRUE h everywhere and pilots outside the usable set."""
    with np.load(path, allow_pickle=False) as src:
        arrays = {k: src[k] for k in src.files}
    arrays["h"] = arrays["h"] * np.exp(0.37j) + 1e-3
    period, delay = arrays["period"], arrays["delay"]
    with np.load(path, allow_pickle=False) as src:
        pilot = src["pilot_obs"].copy()
    for r in range(8):
        for j in range(8):
            for s in range(pilot.shape[0]):
                if s % period[r, j] != 0 or s + delay[r, j] > d:
                    pilot[s, r, j] = pilot[s, r, j] * np.exp(0.9j) + 7e-3
    arrays["pilot_obs"] = pilot
    np.savez(target, **arrays)
    return target


def relabel_copy(path: Path, target: Path, sigma: np.ndarray) -> Path:
    """Copy a route npz applying a joint Rx/Tx relabeling to every whitelisted input."""
    with np.load(path, allow_pickle=False) as src:
        arrays = {k: src[k] for k in src.files}
    arrays["pilot_obs"] = np.take(np.take(arrays["pilot_obs"], sigma, axis=1), sigma, axis=2)
    arrays["period"] = np.take(np.take(arrays["period"], sigma, axis=0), sigma, axis=1)
    arrays["delay"] = np.take(np.take(arrays["delay"], sigma, axis=0), sigma, axis=1)
    arrays["pilot_variance"] = np.take(np.take(arrays["pilot_variance"], sigma, axis=0), sigma, axis=1)
    arrays["weights"] = arrays["weights"][sigma]
    arrays["h"] = np.take(np.take(arrays["h"], sigma, axis=1), sigma, axis=2)
    np.savez(target, **arrays)
    return target


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Plain mkdir under the repo (sandbox-friendly); unique per run, cleaned in tearDownClass.
        cls.scratch = ROOT / ".tmp" / f"acceptance-{os.getpid()}"
        shutil.rmtree(cls.scratch, ignore_errors=True)
        (cls.scratch / "work").mkdir(parents=True, exist_ok=True)
        cls.model = make_model()
        cls.traj = RouteTrajectory(ROUTE)
        cls.work = cls.scratch / "work"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def beam(self, traj: RouteTrajectory, d: int):
        w, diagnostics = self.model.beam(traj.frame_input(d))
        return w, diagnostics

    # -- 1. input invariance -------------------------------------------------
    def test_future_truth_and_undelivered_pilots_are_ignored(self):
        d = 40
        w_clean, _ = self.beam(self.traj, d)
        corrupted = corrupt_copy(ROUTE, self.scratch / "corrupt.npz", d)
        w_corrupt, _ = self.beam(RouteTrajectory(corrupted), d)
        np.testing.assert_array_equal(w_clean, w_corrupt)

    # -- 2. joint renumbering equivariance ------------------------------------
    def _assert_relabel_equivariant(self, path: Path, d: int, sigma: np.ndarray):
        w_orig, _ = self.beam(RouteTrajectory(path), d)
        relabeled = relabel_copy(path, self.scratch / f"relabeled-{path.stem}.npz", sigma)
        w_new, _ = self.beam(RouteTrajectory(relabeled), d)
        # Device index i after relabeling is original device sigma[i].
        np.testing.assert_allclose(w_new, w_orig[sigma], rtol=0, atol=0)

    def test_relabel_equivariance_mid_trajectory(self):
        sigma = np.array([5, 2, 7, 0, 3, 6, 1, 4])
        self._assert_relabel_equivariant(ROUTE, 40, sigma)

    def test_relabel_equivariance_insufficient_window(self):
        sigma = np.array([7, 6, 5, 4, 3, 2, 1, 0])
        self._assert_relabel_equivariant(ROUTE, 1, sigma)

    def test_relabel_equivariance_complete_missing(self):
        sigma = np.array([3, 1, 0, 2, 5, 7, 6, 4])
        frame = self.traj.frame_input(0)
        self.assertFalse(frame.observed.any())
        self._assert_relabel_equivariant(ROUTE, 0, sigma)

    def _weights_override_copy(self, weights: np.ndarray, name: str) -> Path:
        with np.load(ROUTE, allow_pickle=False) as src:
            arrays = {k: src[k] for k in src.files}
        arrays["weights"] = weights.astype(np.float32)
        target = self.scratch / name
        np.savez(target, **arrays)
        return target

    def test_relabel_equivariance_equal_weights(self):
        target = self._weights_override_copy(np.ones(8), "equal-weights.npz")
        sigma = np.array([4, 1, 2, 6, 0, 5, 3, 7])
        self._assert_relabel_equivariant(target, 30, sigma)

    def test_true_symmetry_forces_representative_beams(self):
        with np.load(ROUTE, allow_pickle=False) as src:
            arrays = {k: src[k] for k in src.files}
        arrays["period"] = np.ones_like(arrays["period"])
        arrays["delay"] = np.ones_like(arrays["delay"])
        arrays["pilot_variance"] = np.full_like(arrays["pilot_variance"], 4e-10)
        arrays["weights"] = np.ones(8, dtype=np.float32)
        shared = arrays["pilot_obs"][0, 0, 0].copy()
        for s in range(arrays["pilot_obs"].shape[0]):
            for r in range(8):
                for j in range(8):
                    arrays["pilot_obs"][s, r, j] = shared
        target = self.scratch / "symmetric.npz"
        np.savez(target, **arrays)
        frame = RouteTrajectory(target).frame_input(30)
        self.assertTrue(all(len(g) >= 2 for g in frame.swap_groups) or frame.swap_groups == ())
        w, _ = self.beam(RouteTrajectory(target), 30)
        first = w[0]
        for row in w[1:]:
            np.testing.assert_allclose(row, first, rtol=1e-6, atol=1e-8)

    # -- 3. shapes, dtype, power, frame index ----------------------------------
    def test_beam_shape_dtype_and_power(self):
        w, diagnostics = self.beam(self.traj, 24)
        self.assertEqual(w.shape, (8, 4))
        self.assertEqual(w.dtype, np.complex64)
        power = (np.abs(w.astype(np.complex128)) ** 2).sum(-1)
        np.testing.assert_allclose(power, TX_POWER, rtol=3e-5, atol=1e-10)
        self.assertTrue(diagnostics["power_ok"])

    def test_send_frame_index_and_axis_order(self):
        """The beam must be scored against h[f = d+1] with W rows ordered by Tx."""
        d = 33
        w, _ = self.beam(self.traj, d)
        label = self.traj.frame_label(d + 1)
        rates, wsr, _ = score_physical(label.h[None], w[None], label.weights, label.noise_w)
        # Compare at the complex128 precision used by the physical reference.
        torch_w = torch.from_numpy(np.ascontiguousarray(w))[None].to(torch.complex128)
        torch_h = torch.from_numpy(np.ascontiguousarray(label.h))[None].to(torch.complex128)
        _, wsr_diff = wsr_terms(torch_h, torch_w, torch.from_numpy(label.weights)[None],
                               float(label.noise_w))
        np.testing.assert_allclose(wsr[0], wsr_diff[0].item(), rtol=1e-8, atol=1e-10)
        # A permuted beam must not score the same: confirms rows follow Tx order.
        permuted = w[np.argsort([3, 1, 0, 2, 5, 4, 7, 6])]
        _, wsr_perm, _ = score_physical(label.h[None], permuted[None], label.weights, label.noise_w)
        self.assertFalse(np.isclose(wsr[0], wsr_perm[0]))

    # -- 4. gradients -----------------------------------------------------------
    def test_finite_gradients_end_to_end(self):
        torch.manual_seed(SEED)
        model = make_model()
        model.train()
        frame = self.traj.frame_input(40)
        batch = model.collate([frame])
        batch["swap_groups"] = frame.swap_groups
        label = self.traj.frame_label(41)
        h = torch.from_numpy(label.h[frame.order][:, frame.order])[None]
        loss, _ = model.loss(batch, h, float(label.noise_w))
        loss.backward()
        for name, parameter in list(model.tokenizer.named_parameters()) + list(model.solver.named_parameters()):
            self.assertTrue(parameter.grad is not None, f"no grad for {name}")
            self.assertTrue(torch.isfinite(parameter.grad).all(), f"non-finite grad {name}")

    def test_batch_keeps_per_frame_swap_groups_noise_and_weights(self):
        decisions = (31, 33)
        frames = [self.traj.frame_input(d) for d in decisions]
        frames[0] = replace(frames[0], swap_groups=((0, 1),))
        frames[1] = replace(frames[1], swap_groups=((2, 3),), weights=frames[1].weights * 2)
        labels = [self.traj.frame_label(d + 1) for d in decisions]
        channels = torch.from_numpy(np.stack([label.h[f.order][:, f.order] for label, f in zip(labels, frames)]))
        noises = torch.tensor([labels[0].noise_w, labels[1].noise_w * 1e4], dtype=torch.float64)
        batch = self.model.collate(frames)
        with torch.no_grad():
            beams, _ = self.model(batch)
            loss, _ = self.model.loss(batch, channels, noises)
        self.assertTrue(torch.equal(beams[0, 0], beams[0, 1]))
        self.assertTrue(torch.equal(beams[1, 2], beams[1, 3]))
        reference = []
        for i, frame in enumerate(frames):
            single, _ = self.model.beam(frame)
            np.testing.assert_allclose(beams[i].numpy(), single[frame.order], rtol=2e-5, atol=1e-7)
            _, wsr, _ = score_physical(channels[i:i + 1].numpy(), single[frame.order][None],
                                       frame.weights, float(noises[i]))
            reference.append(float(wsr[0]))
        np.testing.assert_allclose(-float(loss), np.mean(reference), rtol=2e-5)

    # -- 5. checkpoint roundtrip --------------------------------------------------
    def test_checkpoint_roundtrip_identical_beams(self):
        torch.manual_seed(SEED)
        model = make_model()
        path = Path(self.work) / "checkpoint.pt"
        save_checkpoint(path, model, dict(seed=SEED, stage="test"))
        restored, metadata = load_checkpoint(path, BackboneStub())
        restored.eval()
        frame = self.traj.frame_input(50)
        w_a, _ = model.beam(frame)
        w_b, _ = restored.beam(frame)
        np.testing.assert_array_equal(w_a, w_b)
        self.assertEqual(metadata["seed"], SEED)

    def test_zero_qlora_steps_skip_adapter_stage_in_both_modes(self):
        config = TrainConfig(maps_train=1, first_decision=24, last_decision=24,
                             batch_frames=2, stage1_steps=3, eval_steps=2, stage2_steps=0,
                             quick_check_steps=1)
        stats_cache = {}
        for quick in (False, True):
            with self.subTest(quick=quick):
                out = self.work / f"frozen-{quick}"
                with patch.object(BackboneStub, "attach_lora", create=True) as attach:
                    with redirect_stdout(StringIO()):
                        _, summary = train(config, ModelConfig(), out, stub=True, quick=quick,
                                           standardizer_cache=stats_cache)
                attach.assert_not_called()
                final_step = 1 if quick else 3
                self.assertEqual(summary["stage1_steps"], final_step)
                self.assertEqual(summary["stage2_steps"], 0)
                self.assertTrue((out / "checkpoint-final.pt").is_file())
                self.assertFalse((out / "checkpoint-stage2-qlora.pt").exists())
                curve = json.loads((out / summary["curve_file"]).read_text(encoding="utf-8"))
                self.assertEqual(curve["standardizer_source"], "reused" if quick else "fit")
                self.assertEqual(curve["dev_scope"], "subset")
                self.assertEqual(curve["optimizers"]["stage1-frozen-backbone"]["name"], "adamw")
                self.assertEqual(summary["exposure"]["sampled_frames"], 2 * final_step)
                self.assertEqual(summary["exposure"]["unique_maps"], 1)
                self.assertEqual(summary["exposure"]["unique_routes"], summary["exposure"]["unique_frames"])
                self.assertLessEqual(summary["exposure"]["unique_frames"], 2)
                records = curve["evaluations"]
                self.assertEqual([r["step"] for r in records], [1] if quick else [2, 3])
                self.assertTrue(all((out / r["checkpoint"]).is_file() for r in records))
                record = records[-1]
                self.assertEqual(record["exposure"], summary["exposure"])
                self.assertEqual(record["total_steps"], final_step)

    def test_matched_frozen_second_stage_keeps_training_task_modules(self):
        cfg = TrainConfig(maps_train=1, first_decision=24, last_decision=24,
                          batch_frames=1, stage1_steps=1, stage2_steps=2, eval_steps=2)
        out = self.work / "matched-frozen"
        with patch.object(BackboneStub, "attach_lora", create=True) as attach, redirect_stdout(StringIO()):
            _, summary = train(cfg, ModelConfig(), out, stub=True, stage2_adapters=False)
        attach.assert_not_called()
        curve = json.loads((out / summary["curve_file"]).read_bytes())
        self.assertFalse(curve["stage2_adapters"])
        self.assertFalse(summary["stage2_adapters"])
        first, second = curve["evaluations"]
        self.assertEqual((first["stage"], second["stage"]), ("stage1-frozen-backbone", "stage2-frozen-backbone"))
        self.assertEqual((second["step"], second["total_steps"], second["exposure"]["sampled_frames"]), (2, 3, 3))
        optimizers = curve["optimizers"]
        self.assertEqual(optimizers[first["stage"]], optimizers[second["stage"]])
        self.assertEqual([g["group"] for g in optimizers[second["stage"]]["groups"]], ["task"])
        before = torch.load(out / first["checkpoint"], weights_only=True)
        after = torch.load(out / second["checkpoint"], weights_only=True)
        self.assertFalse(after["metadata"]["stage2_adapters"])
        self.assertEqual(after["adapters"], {})
        self.assertFalse(torch.equal(before["task"]["solver"]["direction_head.weight"],
                                     after["task"]["solver"]["direction_head.weight"]))

    def test_nested_training_maps_cover_each_id_quartile(self):
        registered = panel("train").entries
        maps = sorted({m for m, _, _ in registered})
        small = nested_train_maps(registered, 40)
        self.assertEqual(small, nested_train_maps(registered[::-1], 40))
        self.assertEqual(nested_train_maps(registered, len(maps)), set(maps))
        self.assertTrue(small < nested_train_maps(registered, 80))
        self.assertEqual([len(small.intersection(group)) for group in np.array_split(maps, 4)],
                         [10, 10, 10, 10])

    def test_ideal_delivery_scores_all_frames_without_timing_by_default(self):
        entries = [(1000, 0, ROUTE)]
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                path = self.work / f"ideal-beams-{batch_size}.npz"
                with patch("d2d_inkling.score.time") as clock:
                    summary = score_panel(self.model, entries, 25, 27, path, batch_size=batch_size)
                clock.perf_counter.assert_not_called()
                self.assertEqual(summary["delivery_assumption"], "ideal")
                self.assertEqual(summary["frames"], 3)
                self.assertEqual(summary["latency_ms"]["measured_frames"], 0)
                self.assertIsNone(summary["latency_ms"]["on_time_rate"])
                with np.load(path, allow_pickle=False) as records:
                    np.testing.assert_array_equal(records["decision_frame"], [24, 25, 26])
                    np.testing.assert_array_equal(records["send_frame"], [25, 26, 27])
                    self.assertEqual(records["beam"].shape, (3, 8, 4))
                    self.assertTrue(np.isnan(records["latency_ms"]).all())
                    first = np.repeat(records["beam"][:1], repeats=3, axis=0)
                    reference = score_physical(self.traj.true_channel[25:28], first,
                                               self.traj.weights, self.traj.noise_w)[1].mean()
                    self.assertAlmostEqual(summary["first_beam_wsr_bit_s_hz"], reference, places=6)
                    self.assertAlmostEqual(summary["route_first_beam_wsr"]["1000-0"], reference, places=6)

    def test_opt_in_timing_does_not_exclude_late_frames(self):
        entries = [(1000, 0, ROUTE)]
        ideal = score_panel(self.model, entries, 25, 27)
        with patch("d2d_inkling.score.time") as clock:
            clock.perf_counter.side_effect = [0.0, 1.0]
            timed = score_panel(self.model, entries, 25, 27, latency_frames=1)
        self.assertEqual(timed["latency_ms"]["measured_frames"], 1)
        self.assertEqual(timed["latency_ms"]["scope"], "leading_frames")
        self.assertEqual(timed["latency_ms"]["measured_batch_size"], 1)
        self.assertEqual(timed["latency_ms"]["on_time_rate"], 0.0)
        self.assertEqual(timed["frames"], ideal["frames"])
        self.assertEqual(timed["mean_wsr_bit_s_hz"], ideal["mean_wsr_bit_s_hz"])

    def test_batch_fallbacks_saved_per_frame(self):
        model = make_model()
        with torch.no_grad():
            model.solver.direction_head.weight.zero_()
            model.solver.direction_head.bias.zero_()
        path = self.work / "batch-fallbacks.npz"
        summary = score_panel(model, [(1000, 0, ROUTE)], 25, 27, path, batch_size=2)
        with np.load(path, allow_pickle=False) as records:
            np.testing.assert_array_equal(records["fallback"], [8, 8, 8])
            self.assertEqual(summary["fallbacks"], int(records["fallback"].sum()))


@unittest.skipUnless(os.environ.get("D2D_RUN_BASELINE") == "1",
                    "slow; set D2D_RUN_BASELINE=1 to rescore the WMMSE baseline")
class BaselineRescore(unittest.TestCase):
    def test_wmmse_baseline_rescore(self):
        result = subprocess.run([sys.executable, "-m", "d2d_beamforming"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("26.4878698473", result.stdout)
        self.assertIn("1,428", result.stdout)


if __name__ == "__main__":
    unittest.main()
