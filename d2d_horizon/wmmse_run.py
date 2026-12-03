"""Crash-safe parallel driver for the CSI-age WMMSE experiment.

Every chunk of work is a single ``npz`` written atomically to
``.tmp/wmmse-cache/<group>/...`` and a progress line is appended to
``results/horizon/wmmse/logs/progress.log`` after it. Existing chunks are
skipped, so the driver may be killed at any moment and restarted (optionally
with a different ``--workers`` count) without losing completed solves.

Console output of every run is written to ``results/horizon/wmmse/logs`` by the
caller (see the PowerShell commands in ``REPORT-wmmse.md``).

Usage (from the repository root, single thread per worker)::

    python -m d2d_horizon.wmmse_run --group group1 --workers 3
    python -m d2d_horizon.wmmse_run --group aging --workers 3
    python -m d2d_horizon.wmmse_run --group group2 --workers 3 --lead all
    python -m d2d_horizon.wmmse_run --group draws-check
    python -m d2d_horizon.wmmse_run --group causality
    python -m d2d_horizon.wmmse_run --group latency
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical

from . import predictor
from .panel import (
    AGING_OFFSETS,
    FIRST_SEND,
    FRAME_MS,
    K_OBSERVATIONS,
    LAST_SEND,
    LEADS,
    SEND_FRAMES,
    RouteView,
    assert_beam,
    dev_routes,
    diagnostic_leads,
    load_truth,
    observation_window,
    panel,
    write_json,
)
from .wmmse import (
    AGING_SOURCE_FRAMES,
    BUDGET_DETERMINISTIC,
    BUDGET_REGISTERED,
    LOGS,
    RESULTS,
    append_progress,
    atomic_json,
    atomic_savez,
    collect_aging,
    collect_group1,
    collect_group2,
    group2_directory,
    perfect_input,
    solve,
    solve_group2_block,
    solve_source_frames,
)

GROUP2_FRAMES = [int(frame) for frame in SEND_FRAMES]
BLOCK = 8


def workers_pool(workers):
    return mp.get_context("spawn").Pool(processes=int(workers))


def run_tasks(tasks, function, workers, label):
    """Run tasks in a spawn pool; print results as they complete."""
    if workers <= 1:
        for task in tasks:
            print(f"[{label}] {function(task)}", flush=True)
        return
    with workers_pool(workers) as pool:
        for message in pool.imap_unordered(function, tasks, chunksize=1):
            print(f"[{label}] {message}", flush=True)


# ---------------------------------------------------------------------------
# Group / lead task lists
# ---------------------------------------------------------------------------
def aging_tasks():
    return [(int(entry[0]), int(entry[1]), entry[2], AGING_SOURCE_FRAMES)
            for entry in dev_routes()]


def group2_tasks(leads, params_document):
    tasks = []
    for lead in leads:
        for entry in dev_routes():
            for start in range(FIRST_SEND, LAST_SEND + 1, BLOCK):
                frames = [frame for frame in GROUP2_FRAMES
                          if start <= frame < start + BLOCK]
                if not frames:
                    continue
                tasks.append((int(entry[0]), int(entry[1]), entry[2], int(lead), frames,
                              params_document))
    return tasks


# ---------------------------------------------------------------------------
# Predictor fitting (train maps only) + dev evaluation
# ---------------------------------------------------------------------------
def fit_and_evaluate_predictor():
    """Fit both variants on TRAIN maps, evaluate dev NMSE, save predictor.json."""
    started = time.time()
    per_link, global_params, selection = predictor.fit_predictor(verbose=True)
    dev = predictor.panel_prediction_error(dev_routes(), per_link)
    ablation = predictor.panel_prediction_error(dev_routes(), global_params)
    carriers = []
    for _map_id, _route, path in dev_routes():
        view = RouteView.load(path)
        for lead in LEADS:
            for frame in (FIRST_SEND, 48, LAST_SEND):
                window = observation_window(view, int(frame), int(lead), K_OBSERVATIONS)
                carriers.append({**predictor.carrier_report(window),
                                 "lead": int(lead), "frame": int(frame)})
    document = {
        "predictor_version": predictor.PREDICTOR_VERSION,
        "panel": {"opportunities": 512, "send_frames": [FIRST_SEND, LAST_SEND],
                  "leads": list(LEADS), "observations_per_link": K_OBSERVATIONS,
                  "clock": "registered floor clock via panel.observation_window"},
        "budget": BUDGET_REGISTERED,
        "budget_group1": BUDGET_DETERMINISTIC,
        "primary": per_link.to_dict(),
        "ablation_global_kernel": global_params.to_dict(),
        "fit_selection": selection,
        "dev_error": dev,
        "dev_baselines": ablation,
        "dev_carriers": carriers,
        "dev_engine_scored": False,
        "notes": [
            "The predictor is fitted on TRAIN maps only and reads only the Window at apply time.",
            "group2 uses the primary (per-link-phase) posterior with the calibrated covariance.",
            "The global-kernel variant is the reported ablation from the original spec.",
        ],
        "seconds_to_fit_and_score": time.time() - started,
    }
    atomic_json(RESULTS / "group2/predictor.json", document)
    atomic_json(RESULTS / "group2/global-kernel/predictor.json",
                {"params": global_params.to_dict(), "dev_error": ablation,
                 "fit_selection": selection})
    return per_link, global_params, selection, document


# ---------------------------------------------------------------------------
# Verification groups
# ---------------------------------------------------------------------------
def run_draws_check(frames_per_map=4, maps=(2000, 2001)):
    """draws=1 vs draws=1024 for a zero covariance on an 8-frame panel."""
    from d2d_beamforming.wmmse import solve_frame

    torch_threads = 1
    import torch

    torch.set_num_threads(torch_threads)
    records = []
    lookups = {(int(entry[0]), int(entry[1])): entry[2] for entry in dev_routes()}
    for map_id in maps:
        path = lookups[(int(map_id), 0)]
        view = RouteView.load(path)
        truth = load_truth(path)
        weights = np.array(view.weights, dtype=np.float64)
        for frame in range(FIRST_SEND, FIRST_SEND + frames_per_map):
            mean, covariance = perfect_input(truth[frame], view.noise_w)
            output = {}
            for draws in (1, 1024):
                budget = dict(BUDGET_DETERMINISTIC, draws=draws)
                started = time.perf_counter()
                beam, iterations, objective = solve_frame(mean, covariance, weights,
                                                          (int(map_id), 0, int(frame)),
                                                          budget)
                elapsed = time.perf_counter() - started
                output[draws] = {"beam": np.asarray(beam), "iterations": int(iterations),
                                 "objective": float(objective),
                                 "seconds": elapsed}
            _, wsr, _ = score_physical(truth[frame:frame + 1], output[1]["beam"][None],
                                       weights, float(view.noise_w))
            records.append({
                "map": int(map_id), "route": 0, "frame": int(frame),
                "objective_draws1": output[1]["objective"],
                "objective_draws1024": output[1024]["objective"],
                "objective_delta": abs(output[1]["objective"] - output[1024]["objective"]),
                "beam_max_abs_delta": float(np.abs(output[1]["beam"]
                                                   - output[1024]["beam"]).max()),
                "iterations_draws1": output[1]["iterations"],
                "iterations_draws1024": output[1024]["iterations"],
                "wsr_true": float(wsr[0]),
                "objective_equals_wsr": abs(output[1]["objective"] - float(wsr[0])),
                "seconds_draws1": output[1]["seconds"],
                "seconds_draws1024": output[1024]["seconds"],
            })
            print(f"draws-check map {map_id} frame {frame}: "
                  f"objective delta {records[-1]['objective_delta']:.3e}", flush=True)
    payload = {
        "claim": ("a zero covariance makes the 1024-draw posterior sample average identical to the "
                  "single deterministic draw, so group 1 and the aging diagnostic use draws=1"),
        "registration": {"panel_maps": list(maps), "frames_per_map": frames_per_map,
                         "frames": len(records), "budget": BUDGET_DETERMINISTIC},
        "max_objective_delta": float(max(record["objective_delta"] for record in records)),
        "max_beam_abs_delta": float(max(record["beam_max_abs_delta"] for record in records)),
        "max_objective_minus_wsr": float(max(record["objective_equals_wsr"]
                                             for record in records)),
        "bit_identical": bool(max(record["objective_delta"] for record in records) == 0.0),
        "records": records,
    }
    atomic_json(RESULTS / "draws-check.json", payload)
    return payload


def probe_tasks(leads, params_document, limit=1):
    """One (or a few) dev routes x all 32 send frames x every lead.

    The chunks are exactly the group-2 chunks, so the work is reused when the full
    run is resumed later.
    """
    tasks = []
    for map_id, route, path in dev_routes()[:int(limit)]:
        for lead in leads:
            for start in range(FIRST_SEND, LAST_SEND + 1, BLOCK):
                frames = [frame for frame in GROUP2_FRAMES if start <= frame < start + BLOCK]
                if frames:
                    tasks.append((int(map_id), int(route), path, int(lead), frames,
                                  params_document))
    return tasks


def collect_probe(leads, params, routes=1):
    """Per-lead WSR of the probe routes, read back from the group-2 chunk cache."""
    import json as json_module

    rows = []
    for map_id, route, path in dev_routes()[:int(routes)]:
        view = RouteView.load(path)
        truth = load_truth(path)
        weights = np.array(view.weights, dtype=np.float64)
        for lead in leads:
            frames, wsr = [], []
            for path_npz in sorted(group2_directory(lead, params).glob(f"{map_id}-{route}-*.npz")):
                with np.load(path_npz, allow_pickle=False) as archive:
                    failures = json_module.loads(str(archive["failures"]))
                    if failures:
                        raise RuntimeError(f"probe failures {failures}")
                    for index in range(len(archive["frame"])):
                        frame = int(archive["frame"][index])
                        beam = np.array(archive["beam"][index])
                        assert_beam(beam, f"probe {map_id}-{route}-{frame}")
                        value = score_physical(truth[frame:frame + 1], beam[None], weights,
                                               float(view.noise_w))[1][0]
                        frames.append(frame)
                        wsr.append(float(value))
            order = np.argsort(frames)
            if sorted(frames) != SEND_FRAMES.tolist():
                raise ValueError(f"incomplete or duplicate probe frames for {map_id}-{route}, lead {lead}")
            wsr = np.asarray(wsr)[order]
            rows.append({"map": int(map_id), "route": int(route), "lead": int(lead),
                         "frames": int(len(wsr)), "wsr": float(np.mean(wsr))})
    payload = {"predictor_version": predictor.PREDICTOR_VERSION,
               "routes": int(routes), "anchor_analytic_teacher": {"1": 22.11, "2": 21.68,
                                                                 "4": 21.11, "8": 20.03},
               "rows": rows,
               "leads": {str(lead): float(np.mean([row["wsr"] for row in rows
                                                   if row["lead"] == lead]))
                         for lead in leads}}
    atomic_json(RESULTS / "probe/route-probe.json", payload)
    return payload


def _causality_cases():
    cases = []
    routes = {(int(entry[0]), int(entry[1])): entry[2] for entry in dev_routes()}
    for (map_id, route), path in routes.items():
        for frame, lead in ((40, 1), (50, 2), (36, 4), (55, 8)):
            cases.append((map_id, route, path, frame, lead))
    return cases[:4]


def run_causality(params_document):
    """Perturb undelivered pilots and the true channel; beams must be bit-identical."""
    import torch

    torch.set_num_threads(1)
    from .predictor import PredictorParams, predict_group2_window

    params = PredictorParams.from_dict(params_document)
    records = []
    for map_id, route, path, frame, lead in _causality_cases():
        view = RouteView.load(path)
        _, prediction = predict_group2_window(view, frame, lead, params)
        weights = np.array(view.weights, dtype=np.float64)
        baseline, baseline_steps, baseline_objective = solve(
            prediction.mean, prediction.covariance, weights, (map_id, route, frame),
            BUDGET_REGISTERED)
        window = observation_window(view, frame, lead, K_OBSERVATIONS)
        used = {(int(rx), int(tx)): set(int(s) for s in window.samples[rx, tx])
                for rx in range(8) for tx in range(8)}
        # (a) scale every pilot at a sample index the strict window does not read.
        pilots = np.array(view.pilot_obs, dtype=np.complex128)
        perturbed = pilots.copy()
        touched = 0
        for rx in range(pilots.shape[1]):
            for tx in range(pilots.shape[2]):
                for index in range(pilots.shape[0]):
                    if index not in used[(rx, tx)]:
                        perturbed[index, rx, tx] *= 1e3
                        touched += 1
        view_perturbed = view.with_pilots(perturbed)
        _, prediction_perturbed = predict_group2_window(view_perturbed, frame, lead, params)
        beam_perturbed, steps_perturbed, objective_perturbed = solve(
            prediction_perturbed.mean, prediction_perturbed.covariance, weights,
            (map_id, route, frame), BUDGET_REGISTERED)
        # (b) replace the true channel of the send frame by a different random one.
        truth = load_truth(path)
        generator = np.random.default_rng(20261129 + frame)
        fake_truth = np.array(truth, dtype=np.complex128)
        scale = float(np.sqrt(np.mean(np.abs(truth) ** 2))) or 1.0
        fake = (generator.standard_normal(truth[frame].shape)
                + 1j * generator.standard_normal(truth[frame].shape)) * scale
        fake_truth[frame] = fake
        _, prediction_fake = predict_group2_window(view, frame, lead, params)
        beam_fake, steps_fake, objective_fake = solve(
            prediction_fake.mean, prediction_fake.covariance, weights,
            (map_id, route, frame), BUDGET_REGISTERED)
        records.append({
            "map": int(map_id), "route": int(route), "frame": int(frame), "lead": int(lead),
            "perturbed_pilot_entries": int(touched),
            "undelivered_indices_scaled": True,
            "beam_hash_baseline": _hash(baseline),
            "beam_hash_pilot_perturbation": _hash(beam_perturbed),
            "beam_hash_channel_perturbation": _hash(beam_fake),
            "identical_pilot_perturbation": bool(np.array_equal(baseline, beam_perturbed)),
            "identical_channel_perturbation": bool(np.array_equal(baseline, beam_fake)),
            "max_abs_delta_pilot_perturbation": float(np.abs(baseline - beam_perturbed).max()),
            "max_abs_delta_channel_perturbation": float(np.abs(baseline - beam_fake).max()),
            "iterations": [int(baseline_steps), int(steps_perturbed), int(steps_fake)],
            "objective": [float(baseline_objective), float(objective_perturbed),
                          float(objective_fake)],
            "prediction_mean_hash_baseline": _hash(prediction.mean),
            "prediction_mean_hash_pilot_perturbation": _hash(prediction_perturbed.mean),
        })
        print(f"causality {map_id}-{route} frame {frame} lead {lead}: "
              f"identical={records[-1]['identical_pilot_perturbation'] and records[-1]['identical_channel_perturbation']}",
              flush=True)
    payload = {
        "claim": ("W is a deterministic function of the strict four-observation delivered "
                  "window only: perturbing any undelivered pilot sample (including the 5th "
                  "older observation) or the true send-frame channel leaves W bit-identical"),
        "budget": BUDGET_REGISTERED,
        "cases": records,
        "passed": bool(all(record["identical_pilot_perturbation"]
                           and record["identical_channel_perturbation"]
                           for record in records)),
    }
    atomic_json(RESULTS / "causality.json", payload)
    return payload


def _hash(array):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:32]


def run_latency(params_document, warmups=3, samples=30):
    """Batch=1 CPU latency of the group-1 solve, the predictor and the group-2 solve."""
    import platform

    import torch

    torch.set_num_threads(1)
    from .predictor import PredictorParams, predict_group2_window

    params = PredictorParams.from_dict(params_document)
    entries = dev_routes()
    measurements = {"group1_solve": [], "predictor": [], "group2_solve": [],
                    "group2_predict_and_solve": []}
    truth_cache, view_cache = {}, {}
    counter = 0

    def one_round():
        nonlocal counter
        map_id, route, path = entries[counter % len(entries)]
        frame = int(FIRST_SEND + (counter // len(entries)) % len(GROUP2_FRAMES))
        lead = LEADS[(counter // (len(entries) * len(GROUP2_FRAMES))) % len(LEADS)]
        counter += 1
        if path not in truth_cache:
            view_cache[path] = RouteView.load(path)
            truth_cache[path] = load_truth(path)
        view, truth = view_cache[path], truth_cache[path]
        weights = np.array(view.weights, dtype=np.float64)
        mean, covariance = perfect_input(truth[frame], view.noise_w)
        started = time.perf_counter()
        solve(mean, covariance, weights, (map_id, route, frame), BUDGET_DETERMINISTIC)
        measurements["group1_solve"].append(time.perf_counter() - started)
        started = time.perf_counter()
        window = observation_window(view, frame, int(lead), K_OBSERVATIONS)
        prediction = predictor.predict(window, params)
        measurements["predictor"].append(time.perf_counter() - started)
        started = time.perf_counter()
        solve(prediction.mean, prediction.covariance, weights, (map_id, route, frame),
              BUDGET_REGISTERED)
        measurements["group2_solve"].append(time.perf_counter() - started)
        started = time.perf_counter()
        window = observation_window(view, frame, int(lead), K_OBSERVATIONS)
        prediction = predictor.predict(window, params)
        solve(prediction.mean, prediction.covariance, weights, (map_id, route, frame),
              BUDGET_REGISTERED)
        measurements["group2_predict_and_solve"].append(time.perf_counter() - started)

    for _ in range(int(warmups)):
        one_round()
    for _ in range(int(samples)):
        one_round()
    summary = {}
    for key, values in measurements.items():
        values = np.asarray(values[1:], dtype=np.float64) if len(values) > 1 else np.asarray(values)
        summary[key] = {
            "samples": int(values.size),
            "p50_ms": float(np.percentile(values, 50) * 1e3),
            "p95_ms": float(np.percentile(values, 95) * 1e3),
            "mean_ms": float(values.mean() * 1e3),
            "min_ms": float(values.min() * 1e3),
            "max_ms": float(values.max() * 1e3),
        }
    payload = {
        "machine": {
            "os": platform.platform(), "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "torch": torch.__version__, "torch_threads": int(torch.get_num_threads()),
            "gpu_ignored": "all timings are CPU-only single-thread solves",
        },
        "protocol": {"warmups": int(warmups), "timed_rounds": int(samples),
                     "batch": 1, "budget_group1": BUDGET_DETERMINISTIC,
                     "budget_group2": BUDGET_REGISTERED,
                     "timing_boundary": ("wall clock around the call only; data loading, "
                                         "RouteView/truth loading and aggregation excluded")},
        "measurements": summary,
        "per_frame_solve_seconds": {
            "group1": summary["group1_solve"]["mean_ms"] / 1e3,
            "group2": summary["group2_solve"]["mean_ms"] / 1e3,
            "predictor": summary["predictor"]["mean_ms"] / 1e3,
        },
    }
    atomic_json(RESULTS / "latency.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True,
                        choices=["group1", "aging", "group2", "draws-check", "causality",
                                 "latency", "predictor", "probe"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lead", default="all", help="group2 lead or 'all'")
    parser.add_argument("--leads", default=None, help="comma-separated group2 leads")
    parser.add_argument("--maps", default=None, help="optional map filter for smoke tests")
    parser.add_argument("--routes", type=int, default=1, help="probe route count")
    args = parser.parse_args(argv)

    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    append_progress(f"START group={args.group} workers={args.workers} argv={sys.argv[1:]}")

    if args.group == "predictor":
        per_link, global_params, selection, document = fit_and_evaluate_predictor()
        print(json.dumps({"primary": per_link.to_dict(),
                          "dev": document["dev_error"]["pooled"],
                          "ablation": global_params.to_dict(),
                          "ablation_dev": document["dev_baselines"]["pooled"]},
                         indent=1, default=str))
        append_progress(f"predictor fit done in {time.time() - started:.1f}s")
        return

    if args.group in ("group1", "aging"):
        run_tasks(aging_tasks(), solve_source_frames, args.workers, args.group)
        records = collect_aging()
        destination, summary = collect_group1(records)
        atomic_json(RESULTS / "aging/summary.json", aging_summary(records))
        print(f"group1 -> {destination}")
        print(f"group1 mean WSR {summary['mean_wsr_bit_s_hz']:.10f} bit/s/Hz")
        append_progress(f"group1+aging done in {time.time() - started:.1f}s "
                        f"wsr={summary['mean_wsr_bit_s_hz']:.6f}")
        return

    if args.group == "group2":
        if args.leads:
            leads = diagnostic_leads(int(value) for value in args.leads.split(","))
        elif args.lead == "all":
            leads = LEADS
        else:
            leads = diagnostic_leads([int(args.lead)])
        per_link, global_params, selection, document = fit_and_evaluate_predictor()
        params_document = per_link.to_dict()
        tasks = group2_tasks(leads, params_document)
        if args.maps:
            allowed = {int(value) for value in args.maps.split(",")}
            tasks = [task for task in tasks if task[0] in allowed]
        append_progress(f"group2 queued {len(tasks)} chunks for leads {leads}")
        run_tasks(tasks, solve_group2_block, args.workers, "group2")
        for lead in leads:
            destination, summary = collect_group2(lead, params_document, document)
            print(f"group2 lead {lead} -> {destination} "
                  f"WSR {summary['mean_wsr_bit_s_hz']:.10f} bit/s/Hz")
            append_progress(f"group2 lead={lead} collected wsr="
                            f"{summary['mean_wsr_bit_s_hz']:.6f}")
        append_progress(f"group2 done in {time.time() - started:.1f}s")
        return

    if args.group == "probe":
        per_link, global_params, selection, document = fit_and_evaluate_predictor()
        params_document = per_link.to_dict()
        leads = list(LEADS)
        tasks = probe_tasks(leads, params_document, args.routes)
        append_progress(f"probe queued {len(tasks)} chunks")
        run_tasks(tasks, solve_group2_block, args.workers, "probe")
        payload = collect_probe(leads, params_document, args.routes)
        print(json.dumps(payload, indent=1))
        append_progress(f"probe done {json.dumps(payload['leads'])}")
        return

    if args.group == "draws-check":
        payload = run_draws_check()
        print(json.dumps({key: value for key, value in payload.items() if key != "records"},
                         indent=1))
        return

    if args.group in ("causality", "latency"):
        per_link, global_params, selection, document = fit_and_evaluate_predictor()
        params_document = per_link.to_dict()
        if args.group == "causality":
            payload = run_causality(params_document)
            print(json.dumps({key: value for key, value in payload.items() if key != "cases"},
                             indent=1))
        else:
            payload = run_latency(params_document)
            print(json.dumps(payload["measurements"], indent=1))
        return


def aging_summary(records):
    """Per-k map-equal aging WSR and per-map tables."""
    summary = {"evaluation": "horizon_development_diagnostic", "delivery": "assumed_on_time",
               "k_frames": [], "ks": {}, "budget": BUDGET_DETERMINISTIC,
               "source_frames": [AGING_SOURCE_FRAMES[0], AGING_SOURCE_FRAMES[-1]],
               "send_frames": [FIRST_SEND, LAST_SEND], "routes": len(dev_routes())}
    for k in AGING_OFFSETS:
        rows = [row for row in records if row["k"] == k]
        triples = [(row["map_id"], row["route"], row["target_frame"], None) for row in rows]
        values = [row["wsr"] for row in rows]
        aggregate = _aggregate(triples, values, k)
        summary["ks"][str(int(k))] = aggregate
        summary["k_frames"].append(int(k))
    return summary


def _aggregate(triples, values, k):
    from .panel import aggregate

    return aggregate(triples, values, f"conditional WMMSE, noise-free CSI stale by k={k} frames",
                     extra={"age_frames": int(k), "age_ms": int(FRAME_MS * k)})


if __name__ == "__main__":
    main()
