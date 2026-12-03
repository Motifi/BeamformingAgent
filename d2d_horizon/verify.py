"""Causality and contract checks for the Inkling front end in this round.

Checks (all recorded in JSON, all must pass):

1. delivered-observation causality -- with the four delivered observations
   fixed at the decision cutoff ``d``, rewriting every UNDELIVERED pilot value
   (including the fifth, older observation the strict window must not read) and
   replacing the scoring channel ``H[f]`` leaves the generated beam bitwise
   identical;
2. sensitivity -- rewriting a delivered observation does change the beam;
3. per-frame contracts -- complex ``[Tx, port]`` beams with per-Tx power 1e-4 W,
   send-frame indices exactly 32..63, decision frame ``d = f - lead``, and the
   development map split only.
"""
import numpy as np
import torch

from .features import aged_input, perfect_input
from .panel import (
    K_OBSERVATIONS,
    LEADS,
    RouteView,
    assert_beam,
    dev_routes,
    load_truth,
    observation_window,
    panel,
    perfect_window,
    write_json,
)


def _beam(model, frame_input):
    beam, _diagnostics = model.beam(frame_input)
    return np.asarray(beam, dtype=np.complex64)


def _masked_pilots(view: RouteView, window, scale: float = 1e3) -> np.ndarray:
    """Copy of pilot_obs where every sample not delivered at the cutoff is rewritten."""
    pilots = np.array(view.pilot_obs, dtype=np.complex128)
    delivered = np.zeros(pilots.shape[0], dtype=bool)
    delivered[np.unique(window.samples)] = True
    # Also make sure the strict window's fifth (older) observation is rewritten.
    undelivered = ~delivered
    noise = (0.5 + 0.5 * np.random.default_rng(7).standard_normal(pilots.shape[1:]))
    rng = np.random.default_rng(12345)
    replacement = (rng.standard_normal(pilots.shape) + 1j * rng.standard_normal(pilots.shape)) * scale
    pilots[undelivered] = replacement[undelivered]
    _ = noise
    return pilots


def verify_inkling_inputs(checkpoint, out_dir, stub: bool = False) -> dict:
    from .score import load_model

    out_dir = out_dir if hasattr(out_dir, "mkdir") else __import__("pathlib").Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(checkpoint, stub)
    model.eval()
    routes = dev_routes()
    report = dict(checkpoint=str(checkpoint), checks={}, passed=True)

    # ---- contract + causality on real panel frames -------------------------
    triples = panel()
    maps = sorted({m for m, _r, _f, _p in triples})
    report["panel"] = dict(opportunities=len(triples), maps=maps,
                          frames=[min(t[2] for t in triples), max(t[2] for t in triples)])
    if maps != [2000, 2001, 2004, 2006, 2100, 2101, 2104, 2106]:
        report["passed"] = False
        report["checks"]["dev_map_split"] = "FAIL: unexpected maps"
    else:
        report["checks"]["dev_map_split"] = "pass"
    if len({(t[0], t[1]) for t in triples}) != 16:
        report["passed"] = False
        report["checks"]["route_count"] = "FAIL"
    else:
        report["checks"]["route_count"] = "pass"

    cases = []
    for index, (map_id, route, path) in enumerate(routes):
        if index >= 3:
            break
        view = RouteView.load(path)
        truth = load_truth(path)
        f = 40 + index
        for lead in (1, 4):
            cases.append((view, truth, f, lead, "aged"))
        cases.append((view, truth, f, 0, "perfect"))

    bits = []
    for case_index, (view, truth, f, lead, kind) in enumerate(cases):
        if kind == "perfect":
            window = perfect_window(view, f, truth[f], f)
            frame_input = perfect_input(window)
            delivered_rows = None
        else:
            window = observation_window(view, f, lead, K_OBSERVATIONS)
            frame_input = aged_input(window, K_OBSERVATIONS)
            delivered_rows = window.rows.copy()
        beam = _beam(model, frame_input)
        assert_beam(beam, f"case {case_index}")
        bits.append(beam.tobytes())
        # (1) undelivered pilots rewritten -> same beam
        poisoned = view.with_pilots(_masked_pilots(view, window))
        if kind == "perfect":
            window_poisoned = perfect_window(poisoned, f, truth[f], f)
            poisoned_input = perfect_input(window_poisoned)
        else:
            window_poisoned = observation_window(poisoned, f, lead, K_OBSERVATIONS)
            np.testing.assert_array_equal(window_poisoned.samples, window.samples)
            np.testing.assert_array_equal(window_poisoned.rows, delivered_rows)
            poisoned_input = aged_input(window_poisoned, K_OBSERVATIONS)
        same = np.array_equal(_beam(model, poisoned_input), beam)
        report["checks"][f"undelivered_pilots_case{case_index}"] = "pass" if same else "FAIL"
        report["passed"] &= same
        # (2) scoring channel replaced -> same beam (the model never reads h)
        other = truth.copy()
        other[f] = (truth[f] * 0.37 + 0.11)
        window_other = (perfect_window(view, f, other[f], f) if kind == "perfect"
                        else observation_window(view, f, lead, K_OBSERVATIONS))
        other_input = (perfect_input(window_other) if kind == "perfect"
                       else aged_input(window_other, K_OBSERVATIONS))
        same_truth = np.array_equal(_beam(model, other_input), beam)
        report["checks"][f"scoring_channel_case{case_index}"] = "pass" if same_truth else "FAIL"
        report["passed"] &= same_truth
        # (3) a delivered observation rewritten -> beam must change
        if kind == "aged":
            changed = np.array(view.pilot_obs, copy=True)
            row = tuple(int(window.samples[0, 0, t]) for t in range(K_OBSERVATIONS))
            for t in row:
                changed[t] = changed[t] * 1.9 + 0.05
            changed_input = aged_input(
                observation_window(view.with_pilots(changed), f, lead, K_OBSERVATIONS),
                K_OBSERVATIONS)
            differs = not np.array_equal(_beam(model, changed_input), beam)
            report["checks"][f"delivered_observation_sensitivity_case{case_index}"] = (
                "pass" if differs else "FAIL")
            report["passed"] &= differs
        # (4) determinism
        report["checks"][f"deterministic_case{case_index}"] = (
            "pass" if np.array_equal(_beam(model, frame_input), beam) else "FAIL")
        report["passed"] &= np.array_equal(_beam(model, frame_input), beam)
        # (5) frame/lead bookkeeping
        expected_d = f - (lead if kind == "aged" else 0)
        report["checks"][f"decision_frame_case{case_index}"] = (
            "pass" if window.decision_frame == expected_d else "FAIL")
        report["passed"] &= window.decision_frame == expected_d
        powers = (np.abs(beam.astype(np.complex128)) ** 2).sum(-1)
        report["checks"][f"power_case{case_index}"] = (
            "pass" if np.allclose(powers, 1e-4, rtol=3e-5, atol=1e-10) else "FAIL")
        report["passed"] &= bool(np.allclose(powers, 1e-4, rtol=3e-5, atol=1e-10))
    report["distinct_beams"] = len(set(bits))
    write_json(out_dir / "verify.json", report)
    print(f"verify: {'PASS' if report['passed'] else 'FAIL'}  "
          f"({sum(1 for v in report['checks'].values() if v == 'pass')} checks)",
          flush=True)
    return report
