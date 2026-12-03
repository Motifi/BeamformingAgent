"""Conditional WMMSE groups of the CSI-age experiment.

Three groups share the registered fixed-power conditional sample-average WMMSE
solver (:func:`d2d_beamforming.wmmse.solve_frame`): 2 conventional starts, 6
random starts, at most 960 iterations, tolerance 1e-7 with three consecutive
converged steps, per-Tx power 1e-4 W.

  * ``group1`` - perfect instantaneous CSI (``lead = 0``): ``mean =
    sqrt(TX_POWER/noise_w) * H[f]``, ``covariance = 0``, ``draws = 1`` (a
    deterministic single draw; ``draws-check`` proves this is bit-identical to
    1024 draws for a zero covariance).
  * ``aging`` - the same solver applied to a stale but noise-free snapshot
    ``H[o]`` with ``o = f - k`` for ``k in AGING_OFFSETS``; ``k = 0`` is exactly
    group 1 and is asserted to reproduce it.
  * ``group2`` - asynchronous historical CSI: the strict four-observation
    delivered window at cutoff ``d = f - lead`` for ``lead in LEADS``, read by
    :mod:`d2d_horizon.predictor`, then the registered 1024-draw solve.

Axis conventions (identical to ``d2d_horizon.panel``): raw ``h`` and
``pilot_obs`` are complex ``[frame, Rx, Tx, port]``; ``h[r, j]`` is a complex
*row* channel over the four Tx ports; a beam is complex ``W[Tx, port]`` with
``sum |W[j]|^2 = TX_POWER`` watt; the solver mean is the row channel and its
``covariance`` satisfies ``E[conj(h_a) h_b] = covariance_ab``.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.wmmse import solve_frame
from .predictor import PREDICTOR_VERSION

from .panel import (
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
    aggregate,
    assert_beam,
    dev_routes,
    load_truth,
    panel,
    perfect_window,
    score_frames,
    write_json,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results/horizon/wmmse"
CACHE = ROOT / ".tmp/wmmse-cache"
LOGS = RESULTS / "logs"

BUDGET_REGISTERED = {"draws": 1024, "steps": 960, "random_starts": 6, "tolerance": 1e-7}
BUDGET_DETERMINISTIC = {"draws": 1, "steps": 960, "random_starts": 6, "tolerance": 1e-7}
AGING_SOURCE_FRAMES = tuple(range(FIRST_SEND - max(AGING_OFFSETS), LAST_SEND + 1))
# Group-1 opportunities whose solve is shared with the aging cache: source = target.
GROUP1_SOURCE_FRAMES = tuple(int(f) for f in SEND_FRAMES)


# ---------------------------------------------------------------------------
# Atomic output helpers (the machine may be killed at any moment)
# ---------------------------------------------------------------------------
def atomic_savez(path, **arrays):
    """Write an npz atomically: tmp file first, then ``Path.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return path


def atomic_json(path, payload):
    return write_json(path, payload)


def append_progress(message):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}\n"
    with (LOGS / "progress.log").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line)


def aging_chunk(map_id, route):
    return CACHE / "aging" / f"{map_id}-{route}.npz"


def group2_directory(lead, params):
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return CACHE / "group2" / f"{PREDICTOR_VERSION}-{digest}" / f"lead-{lead}"


# ---------------------------------------------------------------------------
# Solver wrapper
# ---------------------------------------------------------------------------
def solve(mean, covariance, weights, identity, budget):
    """One conditional WMMSE solve; returns ``(beam, iterations, objective)``."""
    mean = np.ascontiguousarray(mean, dtype=np.complex128)
    covariance = np.ascontiguousarray(covariance, dtype=np.complex128)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if mean.shape != (N_RX, N_TX, N_PORT):
        raise ValueError(f"bad mean shape {mean.shape}")
    if covariance.shape != (N_RX, N_TX, N_PORT, N_PORT):
        raise ValueError(f"bad covariance shape {covariance.shape}")
    beam, iterations, objective = solve_frame(mean, covariance, weights, identity, budget)
    beam = np.asarray(beam, dtype=np.complex128)
    assert_beam(beam, f"solve {identity}")
    return beam, int(iterations), float(objective)


def perfect_input(h_rows, noise_w):
    """Group-1 / aging solver input: noise-free row CSI, zero covariance, scaled mean."""
    scale = math.sqrt(TX_POWER / float(noise_w))
    mean = np.asarray(h_rows, dtype=np.complex128) * scale
    covariance = np.zeros((N_RX, N_TX, N_PORT, N_PORT), np.complex128)
    return mean, covariance


# ---------------------------------------------------------------------------
# Worker side: per-chunk computation
# ---------------------------------------------------------------------------
def _torch_single_thread():
    torch.set_num_threads(1)


def solve_source_frames(task):
    """Aging/group-1 worker: solve every source frame of one route.

    Returns a dict of arrays keyed by source frame; the same solve serves group 1
    (``k = 0``, target = source) and the aging curve (target = source + k).
    """
    _torch_single_thread()
    map_id, route, path, source_frames = task
    destination = aging_chunk(map_id, route)
    if destination.exists():
        return f"skip aging {map_id}-{route}"
    view = RouteView.load(path)
    truth = load_truth(path)                    # scoring only, after all solves
    weights = np.array(view.weights, dtype=np.float64)
    beams, steps, objectives = [], [], []
    for source in source_frames:
        mean, covariance = perfect_input(truth[int(source)], view.noise_w)
        beam, iterations, objective = solve(mean, covariance, weights,
                                           (map_id, route, int(source)), BUDGET_DETERMINISTIC)
        beams.append(beam)
        steps.append(iterations)
        objectives.append(objective)
    beams = np.stack(beams)
    # Score every (k, target) opportunity that uses these solves.
    k_values, source_rows, target_rows, wsr_rows = [], [], [], []
    for k in AGING_OFFSETS:
        targets = [int(source) + int(k) for source in source_frames
                   if FIRST_SEND <= int(source) + int(k) <= LAST_SEND]
        sources = [int(source) for source in source_frames
                   if FIRST_SEND <= int(source) + int(k) <= LAST_SEND]
        if not targets:
            continue
        index = [list(source_frames).index(source) for source in sources]
        selected = beams[index]
        channel = truth[np.asarray(targets)]
        rates, wsr, _power = score_physical(channel, selected, weights, float(view.noise_w))
        for source, target, beam, value in zip(sources, targets, selected, wsr):
            assert_beam(beam, f"aging {map_id}-{route}-{source}-{k}")
            k_values.append(int(k))
            source_rows.append(int(source))
            target_rows.append(int(target))
            wsr_rows.append(float(value))
    atomic_savez(destination,
                 map_id=np.int64(map_id), route=np.int64(route),
                 source_frame=np.asarray(source_frames, dtype=np.int64),
                 beam=beams, iterations=np.asarray(steps, dtype=np.int64),
                 objective=np.asarray(objectives, dtype=np.float64),
                 k=np.asarray(k_values, dtype=np.int64),
                 source=np.asarray(source_rows, dtype=np.int64),
                 target=np.asarray(target_rows, dtype=np.int64),
                 wsr=np.asarray(wsr_rows, dtype=np.float64))
    append_progress(f"aging map={map_id} route={route} frames={len(source_frames)} "
                    f"rows={len(wsr_rows)}")
    return f"aging {map_id}-{route} done"


def solve_group2_block(task):
    """Group-2 worker: predictor + 1024-draw solve for one (lead, route, block)."""
    _torch_single_thread()
    map_id, route, path, lead, frames, prediction_source = task
    destination = group2_directory(lead, prediction_source) / (
        f"{map_id}-{route}-{int(frames[0])}-{int(frames[-1])}.npz")
    if destination.exists():
        return f"skip group2 lead={lead} {map_id}-{route} block={frames[0]}"
    from .predictor import PredictorParams, predict_group2_window

    params = PredictorParams.from_dict(prediction_source)
    view = RouteView.load(path)
    weights = np.array(view.weights, dtype=np.float64)
    beams, steps, objectives, failures = [], [], [], []
    for frame in frames:
        try:
            window, prediction = predict_group2_window(view, int(frame), int(lead), params)
            beam, iterations, objective = solve(prediction.mean, prediction.covariance,
                                               weights, (map_id, route, int(frame)),
                                               BUDGET_REGISTERED)
        except Exception as error:                       # recorded, never silent
            failures.append(f"{int(frame)}: {type(error).__name__}: {error}")
            beams.append(np.zeros((N_TX, N_PORT), np.complex128))
            steps.append(-1)
            objectives.append(float("nan"))
            continue
        beams.append(beam)
        steps.append(iterations)
        objectives.append(objective)
    atomic_savez(destination,
                 map_id=np.int64(map_id), route=np.int64(route),
                 lead=np.int64(lead), frame=np.asarray(frames, dtype=np.int64),
                 beam=np.stack(beams), iterations=np.asarray(steps, dtype=np.int64),
                 objective=np.asarray(objectives, dtype=np.float64),
                 failures=np.asarray(json.dumps(failures)))
    append_progress(f"group2 lead={lead} map={map_id} route={route} "
                    f"block={int(frames[0])}-{int(frames[-1])} failures={len(failures)}")
    return f"group2 lead={lead} {map_id}-{route} block={int(frames[0])} done"


# ---------------------------------------------------------------------------
# Collector side: assemble deliverables
# ---------------------------------------------------------------------------
def collect_aging():
    """Assemble the complete development aging panel from source-frame solves."""
    records = []
    expected = {(int(k), int(f)) for k in AGING_OFFSETS for f in SEND_FRAMES}
    for map_id, route, path in dev_routes():
        path_npz = aging_chunk(map_id, route)
        if not path_npz.exists():
            raise FileNotFoundError(f"missing aging chunk {path_npz}")
        with np.load(path_npz, allow_pickle=False) as archive:
            if (int(archive["map_id"]), int(archive["route"])) != (map_id, route):
                raise ValueError(f"{path_npz}: route identity mismatch")
            source_frames = archive["source_frame"].tolist()
            if sorted(source_frames) != list(AGING_SOURCE_FRAMES):
                raise ValueError(f"{path_npz}: incomplete or duplicate source frames")
            beams = dict(zip(source_frames, archive["beam"], strict=True))
            seen = set()
            for k, source, target, wsr in zip(archive["k"], archive["source"],
                                              archive["target"], archive["wsr"], strict=True):
                key = (int(k), int(target))
                if key in seen or key not in expected or source != target - k:
                    raise ValueError(f"{path_npz}: invalid aging opportunity {key}, source {source}")
                seen.add(key)
                records.append(dict(
                    map_id=map_id, route=route, k=int(k), source_frame=int(source),
                    target_frame=int(target), wsr=float(wsr), beam=beams[int(source)],
                ))
            if seen != expected:
                raise ValueError(f"{path_npz}: missing aging opportunities {sorted(expected - seen)}")
    records.sort(key=lambda row: (row["k"], row["map_id"], row["route"],
                                  row["target_frame"]))
    aging = RESULTS / "aging/frames.npz"
    atomic_savez(aging,
                 k=np.asarray([r["k"] for r in records], dtype=np.int64),
                 source_frame=np.asarray([r["source_frame"] for r in records], dtype=np.int64),
                 target_frame=np.asarray([r["target_frame"] for r in records], dtype=np.int64),
                 map=np.asarray([r["map_id"] for r in records], dtype=np.int64),
                 route=np.asarray([r["route"] for r in records], dtype=np.int64),
                 wsr=np.asarray([r["wsr"] for r in records], dtype=np.float64),
                 beams=np.stack([r["beam"] for r in records]))
    return records


def collect_group1(aging_records):
    """Group-1 rows are the ``k = 0`` aging rows in the shared panel order."""
    lookup = {}
    for row in aging_records:
        if row["k"] == 0:
            lookup[(row["map_id"], row["route"], row["target_frame"])] = row
    triples = panel()
    beams, wsr = [], []
    for map_id, route, frame, _path in triples:
        row = lookup[(map_id, route, frame)]
        beams.append(row["beam"])
        wsr.append(row["wsr"])
    solve_rows = []
    for map_id, route, _path in dev_routes():
        with np.load(aging_chunk(map_id, route), allow_pickle=False) as archive:
            for frame, iterations, objective in zip(archive["source_frame"],
                                                    archive["iterations"], archive["objective"]):
                if FIRST_SEND <= int(frame) <= LAST_SEND:
                    solve_rows.append((map_id, route, int(frame), int(iterations),
                                       float(objective)))
    solve_lookup = {(m, r, f): (i, o) for m, r, f, i, o in solve_rows}
    iterations, objective = [], []
    for map_id, route, frame, _path in triples:
        count, value = solve_lookup[(map_id, route, frame)]
        iterations.append(count)
        objective.append(value)
    destination = RESULTS / "group1/frames.npz"
    atomic_savez(destination,
                 map=np.asarray([t[0] for t in triples], dtype=np.int64),
                 route=np.asarray([t[1] for t in triples], dtype=np.int64),
                 frame=np.asarray([t[2] for t in triples], dtype=np.int64),
                 wsr=np.asarray(wsr, dtype=np.float64),
                 beams=np.stack(beams),
                 iterations=np.asarray(iterations, dtype=np.int64),
                 objective=np.asarray(objective, dtype=np.float64))
    summary = aggregate(triples, wsr, "conditional WMMSE, perfect instantaneous CSI (lead 0)", lead=0,
                        extra={
                            "budget": BUDGET_DETERMINISTIC,
                            "iteration_statistics": iteration_statistics(iterations),
                            "checks": group1_checks(triples, beams, iterations),
                        })
    atomic_json(RESULTS / "group1/summary.json", summary)
    return destination, summary


def iteration_statistics(iterations):
    values = np.asarray(iterations, dtype=np.float64)
    return {
        "min": int(values.min()), "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)), "max": int(values.max()),
        "share_at_cap": float((values >= BUDGET_REGISTERED["steps"]).mean()),
    }


def group1_checks(triples, beams, iterations):
    """Per-frame contract checks recorded in the summary (all must pass)."""
    beams = np.asarray(beams)
    maps = sorted({int(t[0]) for t in triples})
    dev_maps = sorted({int(entry[0]) for entry in dev_routes()})
    for beam in beams:
        assert_beam(beam)
    per_route = {}
    for (map_id, route, frame) in [(t[0], t[1], t[2]) for t in triples]:
        per_route.setdefault((map_id, route), []).append(frame)
    contiguous = all(list(frames) == SEND_FRAMES.tolist()
                     for frames in per_route.values())
    return {
        "opportunities": int(len(triples)),
        "unique_opportunities": int(len({(t[0], t[1], t[2]) for t in triples})),
        "beam_shape": list(beams.shape[1:]),
        "beam_dtype": str(beams.dtype),
        "per_tx_power_ok": True,
        "send_frames_exactly_32_63": bool(contiguous),
        "maps": maps,
        "map_split_matches_protocol": bool(maps == dev_maps),
        "routes": int(len(per_route)),
        "order_matches_panel": triples == panel(),
        "iterations_at_cap": int(np.sum(np.asarray(iterations) >= 960)),
    }


def collect_group2(lead, params, prediction_document):
    """Assemble ``group2/lead-<lead>/{frames.npz,summary.json}``."""
    triples = panel()
    by_key = {}
    failures = []
    for map_id, route, path in dev_routes():
        blocks = sorted(group2_directory(lead, params).glob(f"{map_id}-{route}-*.npz"))
        if not blocks:
            raise FileNotFoundError(f"missing group2 chunks for lead {lead} {map_id}-{route}")
        for path_npz in blocks:
            with np.load(path_npz, allow_pickle=False) as archive:
                failures.extend(json.loads(str(archive["failures"])))
                for index in range(len(archive["frame"])):
                    by_key[(int(archive["map_id"]), int(archive["route"]),
                            int(archive["frame"][index]))] = (
                        np.array(archive["beam"][index]),
                        int(archive["iterations"][index]),
                        float(archive["objective"][index]))
    beams, wsr, steps, objectives = [], [], [], []
    truth_cache = {}
    for map_id, route, frame, path in triples:
        key = (map_id, route)
        if key not in truth_cache:
            view = RouteView.load(path)
            truth_cache[key] = (load_truth(path), float(view.noise_w),
                                np.array(view.weights, dtype=np.float64))
        truth, noise_w, weights = truth_cache[key]
        beam, count, objective = by_key[(map_id, route, frame)]
        assert_beam(beam, f"group2 lead {lead} {map_id}-{route}-{frame}")
        value = score_physical(truth[frame:frame + 1], beam[None], weights, noise_w)[1][0]
        beams.append(beam)
        wsr.append(float(value))
        steps.append(count)
        objectives.append(objective)
    destination = RESULTS / f"group2/lead-{lead}/frames.npz"
    atomic_savez(destination,
                 map=np.asarray([t[0] for t in triples], dtype=np.int64),
                 route=np.asarray([t[1] for t in triples], dtype=np.int64),
                 frame=np.asarray([t[2] for t in triples], dtype=np.int64),
                 wsr=np.asarray(wsr, dtype=np.float64),
                 beams=np.stack(beams),
                 iterations=np.asarray(steps, dtype=np.int64),
                 objective=np.asarray(objectives, dtype=np.float64))
    error = prediction_document["dev_error"]
    summary = aggregate(triples, wsr, f"conditional WMMSE, asynchronous CSI (lead {lead})",
                        lead=lead,
                        extra={
                            "budget": BUDGET_REGISTERED,
                            "predictor": {"version": PREDICTOR_VERSION, "variant": params["variant"],
                                          "shrink": params["shrink"],
                                          "covariance_inflation": params["covariance_inflation"]},
                            "prediction_nmse": error["leads"][str(lead)],
                            "prediction_nmse_pooled": error["pooled"],
                            "prediction_nmse_baselines": prediction_document[
                                "dev_baselines"]["leads"][str(lead)],
                            "iteration_statistics": iteration_statistics(steps),
                            "failures": failures,
                        })
    atomic_json(RESULTS / f"group2/lead-{lead}/summary.json", summary)
    return destination, summary
