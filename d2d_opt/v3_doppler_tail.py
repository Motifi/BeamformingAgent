"""Fixed-budget continuation of each archived, development-selected WMMSE winner."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.data import load_routes
from .portfolio import ConditionalObjective
from .v3_doppler_long_control import BASE, OUT as EXTENDED


OUT = EXTENDED / "single-tail"


def continue_batch(job):
    path, contract, total, samples, weights, previous, condition = job
    if path.exists():
        with np.load(path) as data:
            if data["contract"].item() != contract:
                raise ValueError("Continuation checkpoint does not match the source and frozen inputs")
        return str(path)
    started = perf_counter()
    mean = samples.mean(1)
    residual = samples - mean[:, None]
    cov = np.einsum("bsrti,bsrtj->brtij", residual.conj(), residual, optimize=True) / samples.shape[1]
    objective = ConditionalObjective(mean, cov, weights, samples.shape[1], samples=samples)
    unit_beam = previous[:, None] / np.sqrt(TX_POWER)
    initial_value = objective.evaluate(unit_beam, gradient=False)[:, 0]
    np.testing.assert_allclose(initial_value, condition, rtol=2e-10, atol=1e-8)
    _, beam, value = next(objective.trajectories(unit_beam, [total // 2]))
    if (value < initial_value - 1e-8).any():
        raise ValueError("Posterior utility decreased during a continuation")
    save_npz(path, contract=contract, beam=beam, conditional=value,
             elapsed=perf_counter()-started, restart_difference=np.abs(initial_value-condition).max())
    return str(path)


def run(seed, total, workers):
    started = perf_counter()
    src = BASE / f"seed-{seed}"
    folder = OUT / f"seed-{seed}"
    chunks = folder / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    source = EXTENDED / f"seed-{seed}/winner-1024.npz" if total == 2048 else folder / f"winner-{total // 2}.npz"
    posterior = src / "posterior.npz"
    receipt = json.loads((src / "posterior.json").read_bytes())
    if file_digest(posterior) != receipt["sha256"]:
        raise ValueError("Frozen posterior differs")
    hashes = {str(source.relative_to(ROOT)): file_digest(source), str(posterior.relative_to(ROOT)): receipt["sha256"],
              "d2d_opt/v3_doppler_tail.py": file_digest(Path(__file__))}
    for module in ("d2d_opt/portfolio.py", "d2d_history/baseline_solver.py", "d2d_beamforming/metrics.py"):
        hashes[module] = file_digest(ROOT / module)
        if hashes[module] != receipt["inputs_sha256"][module]:
            raise ValueError(f"Frozen solver or scoring implementation differs: {module}")
    contract = json.dumps(dict(seed=seed, total=total, hashes=hashes), sort_keys=True)
    with np.load(posterior) as data:
        ids, samples, weights = (data[k] for k in ("ids", "samples", "weights"))
    with np.load(source) as data:
        np.testing.assert_array_equal(ids, np.column_stack([data[k] for k in ("map_id", "route", "frame")]))
        previous, condition = data["beam"], data["conditional"]
    if len(ids) != 624:
        raise ValueError("Incomplete development panel")
    jobs = []
    for i in range(0, len(ids), 12):
        section = slice(i, i + 12)
        path = chunks / f"step-{total}-{i:04d}.npz"
        jobs.append((path, contract, total, samples[section], weights[section], previous[section], condition[section]))
    fresh = sum(not job[0].exists() for job in jobs)
    with ProcessPoolExecutor(workers) as pool:
        paths = []
        for i, path in enumerate(pool.map(continue_batch, jobs), 1):
            paths.append(path)
            if i % 26 == 0:
                print(seed, total, i * 12, flush=True)
    beams, values, timings, roundoff = [], [], [], []
    for path in paths:
        with np.load(path) as data:
            beams.append(data["beam"])
            values.append(data["conditional"])
            timings.append(data["elapsed"].item())
            roundoff.append(data["restart_difference"].item())
    beam, value = np.concatenate(beams), np.concatenate(values)
    routes = load_routes("dev")
    np.testing.assert_array_equal(ids, [(r.map_id, r.route_id, f) for r in routes for f in r.frames])
    truth = np.concatenate([r.h[r.frames] for r in routes])
    actual_weights = np.concatenate([np.tile(r.weights, (len(r.frames), 1)) for r in routes])
    noise = np.concatenate([np.full(len(r.frames), r.noise_w) for r in routes])
    real = score_physical(truth, beam, actual_weights, noise)[1]
    target = folder / f"winner-{total}.npz"
    save_npz(target, map_id=ids[:, 0], route=ids[:, 1], frame=ids[:, 2], beam=beam, conditional=value, wsr=real)
    change = value - condition
    scores = aggregate(ids[:, 0], ids[:, 1], real)
    write_json(folder / f"winner-{total}.json", dict(seed=seed, frames=len(ids), total=total, further_steps=total//2,
        workers=workers, fresh_batches=fresh, total_batches=len(jobs), mean_conditional_gain=float(change.mean()),
        max_conditional_gain=float(change.max()), min_conditional_gain=float(change.min()),
        score=scores, max_abs_conditional_restart_discrepancy=max(roundoff), work_seconds=sum(timings),
        wall_seconds=perf_counter()-started, inputs_sha256=hashes, output_sha256=file_digest(target)))
    print(seed, total, scores["mean_wsr_bit_s_hz"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--budgets", type=int, nargs="+", default=[2048, 4096], choices=(2048, 4096, 8192))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for budget in args.budgets:
        run(args.seed, budget, args.workers)
