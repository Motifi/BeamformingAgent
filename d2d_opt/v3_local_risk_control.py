"""Same-backtest shape50 causal WMMSE, starting with the previously registered strong budget."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import TX_POWER, file_digest
from d2d_history.baseline import aggregate, batch, save_npz, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_direction import OUT as DIRECTIONS
from .v3_direction_api import JointDirections
from .v3_direction_control import solve_batch
from .v3_direction_eval import objective
from .v3_local_risk import calibrated, historical_errors
from .v3_local_risk_eval import OUT


def run(seed):
    started = perf_counter()
    joint = JointDirections(seed)
    torch.set_num_threads(1)
    out = OUT/f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    choices, values, conditions, ids = {}, {}, {}, []
    for r in load_routes("dev"):
        gain = np.sqrt(TX_POWER/r.noise_w)
        for fs in np.array_split(r.frames, 4):
            h = batch(r, 24, fs)
            weights = np.broadcast_to(r.weights, (len(fs), 8))
            mean, errors = joint.posterior(h)
            mean *= gain
            local = historical_errors(h.astype(complex)*gain, mean)
            errors = calibrated(errors*gain, local)[0]["shape50"]
            samples = mean[:, None] + errors
            record = solve_batch((samples, weights))
            obj, _, _ = objective(samples, weights)
            warm = record["empirical128"][:,None]/np.sqrt(TX_POWER)
            _, continued, stop = next(obj.trajectories(warm,[128]))
            record["empirical256_continuation"] = continued
            conditions.setdefault("128",[]).extend(record["condition128"])
            conditions.setdefault("256_continuation",[]).extend(stop)
            for tag in ("gaussian320","empirical16","empirical64","empirical128","empirical256_continuation"):
                beam = record[tag]
                choices.setdefault(tag,[]).append(beam)
                values.setdefault(tag,[]).append(score_physical(r.h[fs],beam,weights,r.noise_w)[1])
            ids.extend((r.map_id,r.route_id,f) for f in fs)
        if len(ids) % 156 == 0:
            print("local WMMSE", seed, len(ids), flush=True)
    ids = np.asarray(ids)
    assert ids.shape == (624,3)
    scores = {tag:aggregate(*ids[:,:2].T,np.concatenate(v)) for tag,v in values.items()}
    prior = json.loads((DIRECTIONS/f"seed-{seed}/strong-control.json").read_bytes())
    old = prior["scores"]["empirical128"]["score"]["map_wsr"]
    both = np.array(conditions["256_continuation"])-np.array(conditions["128"])
    if both.min() < -1e-8: raise ValueError("Conditional WMMSE is not monotone")
    save_npz(out/"strong-control.npz", ids=ids, **{k:np.concatenate(v) for k,v in choices.items()})
    report = dict(seed=seed, frames=624, method="shape50", solver="Identical 64 draws, 320 Gaussian steps, 6 Gaussian starts, 7 empirical starts, 128 empirical steps. Additional convergence check continues the winning empirical beam for another 128 steps.",
                  source_sha256=file_digest(Path(__file__)), prior_solver_sha256=file_digest(Path(__file__).with_name("v3_direction_control.py")),
                  seconds=perf_counter()-started,scores=scores,
                  paired_vs_original_empirical128={k:paired_maps([v["map_wsr"]],old) for k,v in scores.items()},
                  posterior_gain_128_to_256=dict(mean=float(both.mean()),maximum=float(both.max())),
                  real_wsr_128_to_256=paired_maps([scores["empirical256_continuation"]["map_wsr"]],scores["empirical128"]["map_wsr"]))
    write_json(out/"strong-control.json",report)
    print("local WMMSE",seed,{k:round(v["mean_wsr_bit_s_hz"],5) for k,v in scores.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",choices=(0,1,2),default=[0])
    for s in parser.parse_args().seeds: run(s)
