"""Fit, screen and reproduce the equal-history causal WMMSE on development maps.

Run as python -m d2d_history.baseline --k 4. Each K uses the same supervised
training rows, development screening positions and final send frames.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from d2d_beamforming.simulation import ROOT, TX_POWER
from d2d_beamforming.metrics import score_physical
from .data import PROTOCOL_ID, history, load_routes
from .baseline_predictor import forecasts, predictor_error, update_covariance, conditional_covariance
from .baseline_solver import solve

OUT = ROOT / "results/history-v1/baseline"
SCREEN = dict(count=16, steps=48, random_starts=0, tolerance=1e-5)
FINAL = dict(count=32, steps=160, random_starts=2, tolerance=1e-6)
CHECK = dict(count=64, steps=320, random_starts=4, tolerance=1e-7)


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_npz(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batch(route, k, frames):
    return np.stack([history(route.h, int(f), k) for f in frames])


def aggregate(maps, routes, values):
    keys = sorted(set(zip(maps.tolist(), routes.tolist())))
    route_scores = {(m,r): float(np.mean(values[(maps == m) & (routes == r)])) for m,r in keys}
    map_scores = {str(m): float(np.mean([v for (mi,_),v in route_scores.items() if mi == m]))
                  for m in sorted(set(maps.tolist()))}
    return {"mean_wsr_bit_s_hz": float(np.mean(list(map_scores.values()))), "map_wsr": map_scores,
            "route_wsr": {f"{m}-{r}": score for (m,r),score in route_scores.items()}}


def fit_models(train, k):
    if k == 1:
        grid = [(0,0.)]
    else:
        orders = sorted({p for p in (2, 3, 4, 6, 8) if p < k})
        grid = [(p, ridge) for p in orders for ridge in (1e-5, 1e-3, .03)]
    errors = np.zeros((len(grid), 3))
    for r in train:
        f = r.frames[::10]
        x = batch(r, k, f)
        for j, (order, ridge) in enumerate(grid):
            pred = forecasts(x, order, ridge)
            errors[j] += predictor_error(pred, r.h[f].astype(np.complex128)).mean(0)
    errors /= len(train)
    # Keep two distinct orders on cross-link chordal loss. Break ties by
    # relative Gram error for links with more energy. Selection here is train-only.
    ranking = sorted(range(len(grid)), key=lambda j: (errors[j,2], errors[j,1]))
    chosen = []
    for j in ranking:
        if not any(grid[j][0] == p for p,_ in chosen):
            chosen.append(grid[j])
        if len(chosen) == 2:
            break
    if (0,0.) not in chosen:
        chosen.append((0,0.))
    models = []
    for order, ridge in chosen:
        stats = {"counts": np.zeros(10, dtype=int), "sums": np.zeros((10,4,4),complex)}
        for r in train:
            x = batch(r, k, r.frames)
            pred = forecasts(x, order, ridge)
            update_covariance(stats, x, pred, r.h[r.frames])
        cov = stats["sums"] / np.maximum(1, stats["counts"])[:,None,None]
        models.append((order, ridge, cov))
    return models, [{"order": p, "ridge": r, "complex_nmse": err[0], "gram_nmse": err[1],
                     "cross_direction_loss": err[2]} for (p,r),err in zip(grid,errors)]


def prepare(dev, k, config, stride):
    p, ridge, groups = config
    arrays = {key: [] for key in ("map_id","route","frame","mean","covariance","weights","noise_w","truth")}
    for r in dev:
        frames = r.frames[::stride]
        x = batch(r,k,frames)
        pred = forecasts(x,p,ridge)
        cov = conditional_covariance(x, groups)
        for key,val in dict(map_id=np.full(len(x),r.map_id),route=np.full(len(x),r.route_id),
                            frame=frames, mean=pred, covariance=cov,
                            weights=np.broadcast_to(r.weights,(len(x),8)),noise_w=np.full(len(x),r.noise_w),
                            truth=r.h[frames]).items():
            arrays[key].append(val)
    return {key:np.concatenate(v) for key,v in arrays.items()}


def solve_panel(data, inflation, budget, extra_start=None):
    beam, objective, iters, final_gain = [], [], [], []
    for i in range(0,len(data["mean"]),12):
        sl = slice(i,i+12)
        scale = np.sqrt(TX_POWER / data["noise_w"][sl])
        pred = data["mean"][sl] * scale[:,None,None,None]
        cov = data["covariance"][sl] * scale[:,None,None,None,None]**2 * inflation
        settings = dict(budget)
        if inflation == 0:
            settings["count"] = 1
        w, obj, nsteps, gain = solve(pred, cov, data["weights"][sl], **settings,
                                     extra_start=None if extra_start is None else extra_start[sl])
        beam.append(w)
        objective.append(obj)
        iters.append(nsteps)
        final_gain.append(gain)
    w = np.concatenate(beam)
    wsr = score_physical(data["truth"],w,data["weights"],data["noise_w"])[1]
    return dict(beam=w, wsr=wsr, objective=np.concatenate(objective), 
                iterations=np.concatenate(iters), last_gain=np.concatenate(final_gain))


def train_tune(train, dev, k, folder):
    start = time.monotonic()
    models, train_grid = fit_models(train, k)
    print(f"K={k}: training statistics fitted in {time.monotonic()-start:.1f}s",flush=True)
    screen = []
    for j, model in enumerate(models):
        data = prepare(dev, k, model, stride=9)
        # Point and uncertain alternatives all use identical 80 dev positions.
        for inflation in (0., .25, 1., 4.):
            solved = solve_panel(data, inflation, SCREEN)
            metrics = aggregate(data["map_id"], data["route"], solved["wsr"])
            screen.append(dict(model=j, order=model[0], ridge=model[1], inflation=inflation, **metrics))
        print(f"K={k}: screen AR{model[0]} best WSR {max(r['mean_wsr_bit_s_hz'] for r in screen):.4f}",flush=True)
    best = max(screen,key=lambda r:r["mean_wsr_bit_s_hz"])
    order, ridge, covariance = models[best["model"]]
    save_npz(folder/"calibration.npz", order=np.int64(order),ridge=np.float64(ridge),
             covariance=covariance,inflation=np.float64(best["inflation"]))
    write_json(folder/"selection.json", dict(protocol_id=PROTOCOL_ID, k=k,
        train_maps=len({r.map_id for r in train}), train_frames=sum(len(r.frames) for r in train),
        train_rank_frames=sum(len(r.frames[::10]) for r in train), train_grid=train_grid,
        dev_screen_frames=sum(len(r.frames[::9]) for r in dev), screen_budget=SCREEN,
        dev_screen=screen, selected=best, wall_seconds=time.monotonic()-start))
    return (order,ridge,covariance), best["inflation"]


def main(k):
    folder = OUT/f"k{k}"/"screened"
    folder.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    dev = load_routes("dev")
    if (folder/"selection.json").is_file():
        with np.load(folder/"calibration.npz", allow_pickle=False) as record:
            model = int(record["order"]),float(record["ridge"]),record["covariance"]
            inflation = float(record["inflation"])
    else:
        model, inflation = train_tune(load_routes("train"),dev,k,folder)
    data = prepare(dev,k,model,stride=1)
    identifiers = {key:data[key] for key in ("map_id","route","frame")}
    save_npz(folder/"dev-posterior.npz",protocol_id=PROTOCOL_ID,**identifiers,mean=data["mean"],
             covariance=data["covariance"]*inflation,weights=data["weights"],noise_w=data["noise_w"])
    # W[f] depends only on predicted rows and registered weights/noise. Scoring
    # of the physical transmit-time H[f] is done after the solves.
    previous = (json.loads((folder/"summary.json").read_bytes())
                if (folder/"summary.json").is_file() else {})
    reuse = ((folder/"dev-beams.npz").is_file() and previous.get("budget") == FINAL
             and previous.get("beam_sha256") == digest(folder/"dev-beams.npz")
             and previous.get("calibration_sha256") == digest(folder/"calibration.npz")
             and previous.get("posterior_sha256") == digest(folder/"dev-posterior.npz"))
    if reuse:
        with np.load(folder/"dev-beams.npz",allow_pickle=False) as saved:
            result = {key:saved[key] for key in ("beam","objective","iterations","last_gain","wsr")}
            for key in identifiers:
                np.testing.assert_array_equal(identifiers[key], saved[key])
    else:
        result = solve_panel(data,inflation,FINAL)
        save_npz(folder/"dev-beams.npz",protocol_id=PROTOCOL_ID,**identifiers,**result)
    summary = aggregate(data["map_id"],data["route"],result["wsr"])
    print(f"K={k}: final {summary['mean_wsr_bit_s_hz']:.5f}",flush=True)
    # Predetermined 3 frames per route: double samples, iterations and random
    # restarts. Warm-start with the full-panel solution and quantify the change.
    keep = (data["frame"] - dev[0].frames[0]) % 17 == 0
    subset = {name:array[keep] for name,array in data.items()}
    stronger = solve_panel(subset,inflation,CHECK,extra_start=result["beam"][keep])
    save_npz(folder/"convergence-beams.npz",protocol_id=PROTOCOL_ID,
             **{tag:subset[tag] for tag in identifiers},**stronger)
    wsr_delta = stronger["wsr"]-result["wsr"][keep]
    write_json(folder/"summary.json",dict(protocol_id=PROTOCOL_ID,k=k,steps=FINAL["steps"],
        training="complex scalar causal AR, shared over four ports within each link",
        order=model[0],ridge=model[1],covariance_inflation=inflation,
        posterior="physical row-mean and E[conj(error_i)*error_j] in a common row-phase gauge",
        solver="conditional sample-average WMMSE, fixed norm, monotone overrelaxation",
        posterior_sha256=digest(folder/"dev-posterior.npz"),beam_sha256=digest(folder/"dev-beams.npz"),
        calibration_sha256=digest(folder/"calibration.npz"),budget=FINAL,actual_draws=FINAL["count"] if inflation else 1,
        cap_fraction=float(np.mean(result["iterations"] == FINAL["steps"])),
        median_final_max_start_improvement=float(np.median(result["last_gain"])),
        convergence_check=dict(budget=CHECK, frames=int(keep.sum()),
            warm_start_from_final=True, cap_fraction=float(np.mean(stronger["iterations"] == CHECK["steps"])),
            mean_true_wsr_change=float(wsr_delta.mean()),median_absolute_true_wsr_change=float(np.median(abs(wsr_delta))),
            strong_panel_wsr=float(stronger["wsr"].mean()),base_panel_wsr=float(result["wsr"][keep].mean())),
        dev_frames=len(data["frame"]),wall_seconds=time.monotonic()-start,**summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k",type=int,choices=(1,4,8,16,24),required=True)
    main(parser.parse_args().k)
