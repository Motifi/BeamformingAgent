"""Contract, causality and convention tests for the CSI-age WMMSE experiment (CPU only).

Run from the repository root::

    python -m unittest tests.test_horizon_wmmse -v

The expensive end-to-end results are checked only when present on disk (the
data-contract tests skip otherwise). Group-2 calibration is read from
``results/horizon/wmmse/group2/predictor.json`` and is also skipped if absent.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.wmmse import solve_frame
from d2d_horizon import predictor, wmmse
from d2d_horizon.panel import (
    AGING_OFFSETS,
    FIRST_SEND,
    K_OBSERVATIONS,
    LAST_SEND,
    LEADS,
    N_PORT,
    N_RX,
    N_TX,
    SEND_FRAMES,
    RouteView,
    Window,
    assert_beam,
    dev_routes,
    load_truth,
    observation_window,
    panel,
)
from d2d_horizon.wmmse import (
    AGING_SOURCE_FRAMES,
    BUDGET_DETERMINISTIC,
    BUDGET_REGISTERED,
    perfect_input,
    solve,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/horizon/wmmse"


def example_entries(count=2):
    return dev_routes()[:count]


class WindowContractTests(unittest.TestCase):
    """The delivered window must follow the registered pilot clock, never read more."""

    def test_matches_registered_usable_samples(self):
        from d2d_inkling.data import RouteTrajectory

        for map_id, route, path in example_entries(1):
            trajectory = RouteTrajectory(ROOT / path)
            self.addCleanup(trajectory.close)
            view = RouteView.load(path)
            for lead in LEADS:
                for frame in (FIRST_SEND, 48, LAST_SEND):
                    window = observation_window(view, int(frame), int(lead), K_OBSERVATIONS)
                    decision = int(frame) - int(lead)
                    for rx in range(N_RX):
                        for tx in range(N_TX):
                            usable = trajectory.usable_samples(rx, tx, decision)
                            expected = usable[-K_OBSERVATIONS:][::-1]
                            np.testing.assert_array_equal(
                                window.samples[rx, tx], np.asarray(expected, dtype=np.int64),
                                err_msg=f"{map_id}-{route} link {rx},{tx} lead {lead}")

    def test_fifth_observation_is_never_read(self):
        for map_id, route, path in example_entries(1):
            view = RouteView.load(path)
            window = observation_window(view, 48, 2, K_OBSERVATIONS)
            fifth = window.samples[..., -1] - view.period
            self.assertFalse((fifth[..., None] == window.samples).any())
            self.assertTrue((fifth >= 0).all())
            rx, tx = np.indices(view.period.shape)
            perturbed = view.pilot_obs.copy()
            perturbed[fifth, rx, tx] += 1e3 + 1e3j
            np.testing.assert_array_equal(
                observation_window(view.with_pilots(perturbed), 48, 2, K_OBSERVATIONS).rows,
                window.rows)
            perturbed[window.samples[..., -1], rx, tx] += 1e3 + 1e3j
            changed = observation_window(view.with_pilots(perturbed), 48, 2, K_OBSERVATIONS)
            self.assertTrue(np.all(changed.rows[..., -1, :] != window.rows[..., -1, :]))

    def test_ages_match_the_archived_diagnostic(self):
        ages = {lead: [] for lead in LEADS}
        for map_id, route, path in example_entries(2):
            view = RouteView.load(path)
            for lead in LEADS:
                for frame in SEND_FRAMES:
                    ages[lead].append(
                        observation_window(view, int(frame), int(lead), K_OBSERVATIONS)
                        .newest_age_ms())
        for lead, expected in zip(LEADS, (60.0, 72.0, 96.0, 144.0)):
            values = np.concatenate([value.ravel() for value in ages[lead]])
            self.assertAlmostEqual(float(np.median(values)), expected, places=9)


class PredictorContractTests(unittest.TestCase):
    """The causal predictor must be a deterministic function of the window alone."""

    @classmethod
    def setUpClass(cls):
        cls.params = predictor.PredictorParams("per-link-phase", shrink=0.5,
                                               envelope=predictor.TemporalEnvelope((1.0,), (0.9,)))
        path = RESULTS / "group2/predictor.json"
        cls.document = json.loads(path.read_bytes()) if path.exists() else None

    def test_prediction_ignores_undelivered_pilots(self):
        for map_id, route, path in example_entries(1):
            view = RouteView.load(path)
            window = observation_window(view, 44, 4, K_OBSERVATIONS)
            baseline = predictor.predict(window, self.params)
            used = np.zeros(view.pilot_obs.shape[:-1], dtype=bool)
            rx, tx = np.indices(view.period.shape)
            used[window.samples, rx[..., None], tx[..., None]] = True
            perturbed = view.pilot_obs.copy()
            perturbed[~used] += 1e3 + 1e3j
            shifted = predictor.predict(
                observation_window(view.with_pilots(perturbed), 44, 4, K_OBSERVATIONS),
                self.params)
            np.testing.assert_array_equal(baseline.mean, shifted.mean)
            np.testing.assert_array_equal(baseline.covariance, shifted.covariance)

    def test_covariance_is_hermitian_psd_and_finite(self):
        for map_id, route, path in example_entries(1):
            view = RouteView.load(path)
            for lead in LEADS:
                for frame in (FIRST_SEND, 55):
                    prediction = predictor.predict(
                        observation_window(view, int(frame), int(lead), K_OBSERVATIONS),
                        self.params)
                    predictor.assert_row_covariance(prediction.covariance, "test")
                    self.assertEqual(prediction.mean.shape, (N_RX, N_TX, N_PORT))
                    self.assertEqual(prediction.covariance.shape,
                                     (N_RX, N_TX, N_PORT, N_PORT))
                    self.assertTrue(np.isfinite(prediction.mean).all())

    def test_alias_candidates_cover_the_sampling_lattice(self):
        view = RouteView.load(example_entries(1)[0][2])
        window = observation_window(view, 50, 1, K_OBSERVATIONS)
        candidates, weights, info = predictor.carrier_candidates(window)
        self.assertEqual(candidates.shape[-1], max(int(view.period.max()), 1))
        np.testing.assert_allclose(weights.sum(-1), 1.0, rtol=0, atol=1e-12)
        for index in range(candidates.shape[-1]):
            mask = view.period > index
            self.assertTrue(np.all(weights[..., index][mask] > 0.0))
            self.assertTrue(np.all(weights[..., index][~mask] == 0.0))

    def test_carrier_recovers_a_known_doppler(self):
        truth = 0.6
        samples = np.broadcast_to(np.arange(50, 42, -2), (N_RX, N_TX, 4))
        period = np.full((N_RX, N_TX), 2, dtype=np.int64)
        # A coherent row with zero port sum separates matched port products
        # from spurious cross-port terms in the phase estimate.
        rows = np.exp(1j * truth * samples[..., None]) * np.array([1, -1, 0, 0])
        window = Window(map_id=0, route=0, target_frame=52, decision_frame=51, samples=samples,
                        rows=rows, valid=np.ones(samples.shape, dtype=bool), period=period,
                        delay=np.ones((N_RX, N_TX), dtype=np.int64),
                        pilot_variance=np.full((N_RX, N_TX), 1e-30),
                        weights=np.ones(N_RX), noise_w=TX_POWER)
        theta, info = predictor.link_carriers(window)
        np.testing.assert_allclose(theta, truth, atol=1e-8)

    def test_carrier_mixture_preserves_received_power_for_complex_beams(self):
        view = RouteView.load(example_entries(1)[0][2])
        window = observation_window(view, 44, 4, K_OBSERVATIONS)
        result = predictor.predict(window, self.params)
        candidates, weights, _ = predictor.carrier_candidates(window)
        beam = np.array([1, -1j, 0.5j, -0.25], dtype=np.complex128)
        expected = np.zeros_like(result.mean[..., 0].real)
        for index in range(candidates.shape[-1]):
            temporal, forward = predictor.envelope_blocks(
                window, self.params.envelope, candidates[..., index])
            mean, covariance = predictor.lmmse_core(
                result.prior, window.scaled_rows(), window.scaled_variance(), temporal, forward)
            power = abs(mean @ beam) ** 2 + (beam.conj() @ covariance @ beam).real
            expected += weights[..., index] * power
        actual = abs(result.mean @ beam) ** 2 + (beam.conj() @ result.covariance @ beam).real
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)

    def test_lead_monotonicity_and_baseline(self):
        if self.document is None:
            self.skipTest("predictor calibration artifact unavailable")
        document = self.document["dev_error"]["leads"]
        values = [document[str(lead)]["pooled_nmse"] for lead in LEADS]
        self.assertLessEqual(values[0], values[-1] + 1e-9)
        for value in values:
            self.assertLessEqual(value, 1.0 + 1e-9)
        for lead in LEADS:
            self.assertAlmostEqual(document[str(lead)]["zero_nmse"], 1.0, places=12)

    def test_global_kernel_ablation_is_uninformative(self):
        if self.document is None:
            self.skipTest("predictor calibration artifact unavailable")
        values = [row["pooled_nmse"] for row in
                  self.document["dev_baselines"]["leads"].values()]
        for value in values:
            self.assertGreater(value, 0.98)


class SolverContractTests(unittest.TestCase):
    """The registered solver must be reused unchanged, with the registered budgets."""

    def test_budgets_match_the_registration(self):
        registered = json.loads((ROOT / "protocol/wmmse.json").read_bytes())["budget"]
        self.assertEqual(BUDGET_REGISTERED["draws"], registered["draws"])
        self.assertEqual(BUDGET_REGISTERED["steps"], registered["steps"])
        self.assertEqual(BUDGET_REGISTERED["random_starts"], registered["random_starts"])
        self.assertEqual(BUDGET_REGISTERED["tolerance"], registered["tolerance"])
        self.assertEqual(BUDGET_DETERMINISTIC["draws"], 1)
        self.assertEqual(BUDGET_DETERMINISTIC["steps"], 960)

    def test_zero_covariance_objective_is_the_true_wsr(self):
        map_id, route, path = example_entries(1)[0]
        view = RouteView.load(path)
        truth = load_truth(path)
        frame = 40
        mean, covariance = perfect_input(truth[frame], view.noise_w)
        beam, iterations, objective = solve(mean, covariance,
                                            np.array(view.weights, dtype=np.float64),
                                            (map_id, route, frame), BUDGET_DETERMINISTIC)
        assert_beam(beam, "unit test")
        self.assertGreater(iterations, 0)
        _, wsr, _ = score_physical(truth[frame:frame + 1], beam[None],
                                   np.array(view.weights, dtype=np.float64), view.noise_w)
        self.assertLess(abs(float(wsr[0]) - objective), 1e-9)

    def test_solver_is_deterministic(self):
        map_id, route, path = example_entries(1)[0]
        view = RouteView.load(path)
        truth = load_truth(path)
        mean, covariance = perfect_input(truth[41], view.noise_w)
        weights = np.array(view.weights, dtype=np.float64)
        first = solve(mean, covariance, weights, (map_id, route, 41), BUDGET_DETERMINISTIC)
        second = solve(mean, covariance, weights, (map_id, route, 41), BUDGET_DETERMINISTIC)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertEqual(first[2], second[2])


class ResultContractTests(unittest.TestCase):
    """End-to-end deliverables: shapes, order, frame indices, map split, tools."""

    def test_aging_collector_joins_beams_to_the_source_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = np.array(AGING_SOURCE_FRAMES[::-1])
            k = np.repeat(AGING_OFFSETS, len(SEND_FRAMES))
            targets = np.tile(SEND_FRAMES, len(AGING_OFFSETS))
            beams = np.broadcast_to(sources[:, None, None], (len(sources), N_TX, N_PORT))
            with patch.object(wmmse, "CACHE", root / "cache"), patch.object(wmmse, "RESULTS", root), \
                    patch.object(wmmse, "dev_routes", return_value=[(42, 0, "fixture")]):
                wmmse.atomic_savez(wmmse.aging_chunk(42, 0), map_id=42, route=0,
                                   source_frame=sources, beam=beams, source=targets - k,
                                   target=targets, k=k, wsr=np.zeros_like(targets))
                wmmse.collect_aging()
                with np.load(root / "aging/frames.npz", allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive["beams"][:, 0, 0], targets - k)

    def test_group1_frames(self):
        path = RESULTS / "group1/frames.npz"
        if not path.exists():
            self.skipTest("group1 results not produced yet")
        with np.load(path, allow_pickle=False) as archive:
            triples = panel()
            np.testing.assert_array_equal(archive["map"], [t[0] for t in triples])
            np.testing.assert_array_equal(archive["route"], [t[1] for t in triples])
            np.testing.assert_array_equal(archive["frame"], [t[2] for t in triples])
            self.assertEqual(len(archive["wsr"]), 512)
            self.assertEqual(archive["beams"].shape, (512, N_TX, N_PORT))
            self.assertEqual(archive["beams"].dtype, np.complex128)
            self.assertEqual(archive["wsr"].dtype, np.float64)
            self.assertEqual(archive["iterations"].shape, (512,))
            self.assertEqual(sorted(set(archive["map"].tolist())),
                             sorted({int(entry[0]) for entry in dev_routes()}))
            for beam in archive["beams"]:
                assert_beam(beam)
            frames = archive["frame"].reshape(16, 32)
            np.testing.assert_array_equal(frames, np.tile(SEND_FRAMES, (16, 1)))

    def test_aging_frames_and_group1_consistency(self):
        path = RESULTS / "aging/frames.npz"
        if not path.exists():
            self.skipTest("aging results not produced yet")
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(sorted(set(archive["k"].tolist())), list(AGING_OFFSETS))
            self.assertTrue(set(archive["source_frame"].tolist())
                            <= set(AGING_SOURCE_FRAMES))
            zero = archive["k"] == 0
            np.testing.assert_array_equal(archive["source_frame"][zero],
                                          archive["target_frame"][zero])
            target, source, k = archive["target_frame"], archive["source_frame"], archive["k"]
            np.testing.assert_array_equal(source, target - k)
            maps, routes, beams, stored = archive["map"], archive["route"], archive["beams"], archive["wsr"]
            np.testing.assert_allclose((np.abs(beams) ** 2).sum(-1), TX_POWER, rtol=3e-5, atol=1e-10)
            for m, r, route_path in dev_routes():
                mask = (maps == m) & (routes == r)
                keys = sorted(zip(k[mask].tolist(), target[mask].tolist()))
                self.assertEqual(keys, [(offset, f) for offset in AGING_OFFSETS for f in SEND_FRAMES])
                view = RouteView.load(route_path)
                truth = load_truth(route_path)[target[mask]]
                recalculated = score_physical(truth, beams[mask], view.weights, view.noise_w)[1]
                np.testing.assert_allclose(stored[mask], recalculated, rtol=0, atol=1e-12)
        group1 = RESULTS / "group1/frames.npz"
        if group1.exists():
            with np.load(group1, allow_pickle=False) as one, \
                    np.load(path, allow_pickle=False) as aging:
                lookup = {(int(m), int(r), int(f)): (float(w), b)
                          for m, r, f, w, b in zip(aging["map"][aging["k"] == 0],
                                                   aging["route"][aging["k"] == 0],
                                                   aging["target_frame"][aging["k"] == 0],
                                                   aging["wsr"][aging["k"] == 0],
                                                   aging["beams"][aging["k"] == 0])}
                for map_id, route, frame, value, beam in zip(one["map"], one["route"],
                                                             one["frame"], one["wsr"],
                                                             one["beams"]):
                    other_value, other_beam = lookup[(int(map_id), int(route), int(frame))]
                    self.assertEqual(float(value), other_value)
                    np.testing.assert_array_equal(beam, other_beam)

    def test_group2_frames(self):
        for lead in LEADS:
            path = RESULTS / f"group2/lead-{lead}/frames.npz"
            if not path.exists():
                self.skipTest(f"group2 lead {lead} not produced yet")
            with np.load(path, allow_pickle=False) as archive:
                triples = panel()
                np.testing.assert_array_equal(archive["map"], [t[0] for t in triples])
                np.testing.assert_array_equal(archive["frame"], [t[2] for t in triples])
                self.assertEqual(len(archive["wsr"]), 512)
                self.assertEqual(archive["beams"].shape, (512, N_TX, N_PORT))
                for beam in archive["beams"]:
                    assert_beam(beam)


class ConventionTests(unittest.TestCase):
    """Numerical proof of the row-covariance conventions (see predictor docstring)."""

    def test_convention_report_passes(self):
        report = predictor.convention_report(replications=8000, draws=40000)
        self.assertTrue(report["posterior_convention"]["passes"])
        self.assertTrue(report["synthetic_process"]["blocks_pass"])
        self.assertTrue(report["row_estimator"]["passes"])
        self.assertTrue(report["unconjugated_cross_block"]["passes"])
        self.assertTrue(report["transposed_prior"]["passes"])


if __name__ == "__main__":
    unittest.main()
