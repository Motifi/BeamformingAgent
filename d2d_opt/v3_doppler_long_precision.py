"""Quantify errors from restarting WMMSE at 256 steps, including the issued true rate."""
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from .portfolio import ConditionalObjective, conventional, protected_candidates, top_candidates
from .v3_doppler_long_control import BASE, OUT


def projector(beams):
    return beams[..., :, None] * beams[..., None, :].conj() / TX_POWER


def audit(seed, routes):
    started = perf_counter()
    take = np.array([0, 311, 623])
    source = BASE / f"seed-{seed}"
    folder = OUT / f"seed-{seed}"
    ids = np.array([(r.map_id, r.route_id, f) for r in routes for f in r.frames])[take]
    truth = np.concatenate([r.h[r.frames] for r in routes])[take]
    true_weights = np.concatenate([np.tile(r.weights, (len(r.frames), 1)) for r in routes])[take]
    noise = np.concatenate([np.full(len(r.frames), r.noise_w) for r in routes])[take]
    with np.load(source / "posterior.npz") as data:
        np.testing.assert_array_equal(ids, data["ids"][take])
        samples, weights = data["samples"][take], data["weights"][take]
    with np.load(source / "gaussian320.npz") as data:
        gaussian = data["beam"][take] / np.sqrt(TX_POWER)
    mean = samples.mean(1)
    residual = samples - mean[:, None]
    cov = np.einsum("bsrti,bsrtj->brtij", residual.conj(), residual, optimize=True) / samples.shape[1]
    objective = ConditionalObjective(mean, cov, weights, samples.shape[1], samples=samples)
    protected = top_candidates(objective, protected_candidates(mean, cov, weights), 4)
    starts = np.concatenate([protected, conventional(mean), gaussian[:, None]], axis=1)
    frame = np.arange(len(take))
    checks = {}
    with np.load(folder / "all-starts.npz") as stored:
        np.testing.assert_array_equal(stored["ids"][take], ids)
        for mark, beam, value in objective.trajectories(starts, [256, 512, 1024], all_starts=True):
            old_beam = stored["beam256" if mark == 256 else f"all_beam{mark}"][take]
            old_value = stored[f"all_condition{mark}"][take]
            winner = value.argmax(1)
            old_winner = stored[f"winner{mark}"][take]
            issued = beam[frame, winner]
            old_issued = old_beam[frame, old_winner]
            real = score_physical(truth, issued, true_weights, noise)[1]
            old_real = score_physical(truth, old_issued, true_weights, noise)[1]
            projection_error = float(np.abs(projector(beam) - projector(old_beam)).max())
            objective_error = float(np.abs(value - old_value).max())
            same = bool(np.array_equal(winner, old_winner))
            checks[mark] = dict(max_abs_tx_projector_difference=projection_error,
                max_abs_conditional_wsr_difference=objective_error, same_winner=same,
                original_all_trajectory_tolerance_passed=bool(projection_error <= .001 and objective_error <= .0001 and same),
                issued_max_abs_tx_projector_difference=float(np.abs(projector(issued) - projector(old_issued)).max()),
                issued_max_abs_conditional_wsr_difference=float(np.abs(value[frame, winner] - old_value[frame, old_winner]).max()),
                issued_true_wsr_direct=real.tolist(), issued_true_wsr_resumed=old_real.tolist(),
                issued_max_abs_true_wsr_difference=float(np.abs(real - old_real).max()),
                winner_direct=winner.tolist(), winner_resumed=old_winner.tolist())
    result = dict(seed=seed, ids=ids.tolist(), all_starts=7, checks=checks, seconds=perf_counter()-started,
        direct="Uninterrupted on all 7 starts; archived results restart at 256 then process 1 and 6 starts separately.",
        sources={p.name:file_digest(p) for p in (Path(__file__), source / "posterior.npz", folder / "all-starts.npz")})
    write_json(folder / "direct-audit.json", result)
    print(seed, [(mark, data['same_winner'], data['issued_max_abs_true_wsr_difference']) for mark, data in checks.items()], flush=True)


if __name__ == "__main__":
    routes = load_routes("dev")
    for seed in (0, 1, 2):
        audit(seed, routes)
    copy = OUT / "sources/d2d_opt" / Path(__file__).name
    copy.parent.mkdir(parents=True, exist_ok=True)
    content = Path(__file__).read_bytes()
    if copy.exists() and copy.read_bytes() != content:
        raise FileExistsError(copy)
    if not copy.exists():
        copy.write_bytes(content)
