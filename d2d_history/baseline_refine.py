"""Refine the development WMMSE after the first budget-doubling check.

The first-stage data and results stay in kK/screened. Run this module once
per registered K; it also runs that first stage when reproducing from scratch.
"""
import argparse
import json
import platform
import time

from .baseline import (OUT, ROOT, TX_POWER, PROTOCOL_ID, aggregate, batch, digest, load_routes,
                       main as coarse_run, prepare, save_npz, solve_panel, write_json)
from .baseline_predictor import forecasts, update_covariance, conditional_covariance
from .baseline_solver import draws, solve
import numpy as np

GRID = dict(count=32, steps=80, random_starts=1, tolerance=1e-5)
LARGE = dict(count=64, steps=320, random_starts=4, tolerance=1e-6, fixed_steps=True)
CHECK = dict(count=128, steps=640, random_starts=6, tolerance=1e-7)


def refit(train,k,order,ridge):
    stats = {"counts": np.zeros(10,dtype=int),"sums":np.zeros((10,4,4),complex)}
    for r in train:
        x = batch(r,k,r.frames)
        pred = forecasts(x,order,ridge)
        update_covariance(stats,x,pred,r.h[r.frames])
    return order,ridge,stats["sums"]/np.maximum(1,stats["counts"])[:,None,None]


def select(folder,dev,k):
    with np.load(folder/"screened"/"calibration.npz",allow_pickle=False) as old:
        model = int(old["order"]),float(old["ridge"]),old["covariance"]
    models = [model]
    # Larger K can fit additional coherent paths. Include a higher order than
    # the best train-ranked coarse fit as a direct development WSR candidate.
    extra_orders = {1: [], 4: [], 8:[5], 16:[8,10], 24:[8,12,16]}
    extra = [p for p in extra_orders[k] if p != model[0]]
    if extra:
        train = load_routes("train")
        models.extend(refit(train,k,p,.001) for p in extra)
    all_rows = []
    for j,model in enumerate(models):
        data = prepare(dev,k,model,stride=7)
        rows = []
        for mult in (0., .03125, .09375, .25, .5):
            solved = solve_panel(data,mult,GRID)
            summary = aggregate(data["map_id"],data["route"],solved["wsr"])
            row = dict(model=j,order=model[0],ridge=model[1],inflation=mult,**summary)
            rows.append(row)
        all_rows.extend(rows)
        print(f"K={k}, AR{model[0]} refined screen best {max(a['mean_wsr_bit_s_hz'] for a in rows):.5f}",flush=True)
    best = max(all_rows,key=lambda r:r["mean_wsr_bit_s_hz"])
    model = models[best["model"]]
    save_npz(folder/"calibration.npz",order=np.int64(model[0]),ridge=np.float64(model[1]),
             covariance=model[2],inflation=np.float64(best["inflation"]))
    write_json(folder/"selection.json",dict(protocol_id=PROTOCOL_ID,k=k,
        prior="screened/selection.json",grid_budget=GRID,dev_screen_frames=len(data["frame"]),
        dev_screen=all_rows,selected=best))
    return model,best["inflation"]


def posterior_scores(data,beam,inflation):
    """Compare frozen beams on exactly the same 256-sample objective."""
    scale = np.sqrt(TX_POWER/data["noise_w"])
    mean = data["mean"]*scale[:,None,None,None]
    cov = data["covariance"] * inflation * scale[:,None,None,None,None]**2
    h = draws(mean,cov,256 if inflation else 1)
    rx = np.einsum("bsrtp,btp->bsrt",h,beam/np.sqrt(TX_POWER))
    powers = abs(rx)**2
    idx = np.arange(8)
    signal = powers[...,idx,idx].copy()
    powers[...,idx,idx] = 0
    return (np.log2(1 + signal/(1+powers.sum(-1))) * data["weights"][:,None,:]).sum(-1).mean(-1)


def predict_beam(history,weights,noise_w,model,inflation):
    """Public single-decision inference using the frozen training calibration."""
    x = np.ascontiguousarray(history)[None]
    if x.ndim != 5 or x.shape[2:] != (8,8,4) or not np.iscomplexobj(x):
        raise ValueError("Expected a complete complex [K,Rx,Tx,port] observation")
    norm = np.sqrt(TX_POWER/noise_w)
    pred = forecasts(x,model[0],model[1]) * norm
    cov = conditional_covariance(x,model[2]) * (norm**2 * inflation)
    settings = dict(LARGE)
    if not inflation:
        settings["count"] = 1
    return solve(pred,cov,np.asarray(weights)[None],**settings)[0][0]


def load_policy(k):
    """Build a deployment callable from a finalized, hash-checked K calibration."""
    folder = OUT/f"k{k}"
    record = json.loads((folder/"summary.json").read_bytes())
    path = folder/"calibration.npz"
    if (record["protocol_id"] != PROTOCOL_ID or record["k"] != k or record["budget"] != LARGE
            or digest(path) != record["calibration_sha256"]):
        raise ValueError("Incomplete or inconsistent frozen WMMSE calibration")
    with np.load(path,allow_pickle=False) as saved:
        model = int(saved["order"]),float(saved["ridge"]),saved["covariance"]
        inflation = float(saved["inflation"])
    def infer(x,weights,noise_w):
        if np.shape(x) != (k,8,8,4):
            raise ValueError(f"Frozen WMMSE expects exactly {k} synchronous snapshots")
        return predict_beam(x,weights,noise_w,model,inflation)
    return infer


def latency(folder,dev,k,full=False):
    timings,maps,routes,frames = [],[],[],[]
    timed_beams = []
    frozen_policy = load_policy(k)
    def infer(route,f):
        x = batch(route,k,[f])[0]
        return frozen_policy(x,route.weights,route.noise_w)
    for _ in range(3):
        infer(dev[0],dev[0].frames[0])
    for r in dev:
        for f in r.frames[::1 if full else 16]:
            tic = time.perf_counter_ns()
            beam = infer(r,f)
            ms = (time.perf_counter_ns()-tic) / 1e6
            np.testing.assert_allclose(np.sum(abs(beam)**2,axis=-1), TX_POWER,rtol=1e-9)
            timings.append(ms); maps.append(r.map_id); routes.append(r.route_id); frames.append(f)
            timed_beams.append(beam)
    timed_beams = np.stack(timed_beams)
    with np.load(folder/"dev-beams.npz",allow_pickle=False) as stored:
        keys = zip(stored["map_id"],stored["route"],stored["frame"],strict=True)
        by_key = dict(zip(keys,stored["beam"],strict=True))
    reference = np.stack([by_key[key] for key in zip(maps,routes,frames,strict=True)])
    def project(w):
        return w[..., :,None] * w[...,None,:].conj() / TX_POWER
    difference = float(np.max(abs(project(timed_beams)-project(reference))))
    save_npz(folder/"latency.npz",ms=timings,map_id=maps,route=routes,frame=frames,beam=timed_beams,protocol_id=PROTOCOL_ID)
    return dict(batch=1,unit="ms",samples=len(timings),warmup=3,device="CPU",cpu=platform.processor(),
                max_normalized_tx_beam_projector_error_vs_batch=difference,
                send_frames_per_route=dev[0].frames[::1 if full else 16].tolist(),
                timing="observed history copy through calibrated posterior and physical beam ready",
                p50=float(np.percentile(timings,50)),p95=float(np.percentile(timings,95)),
                p99=float(np.percentile(timings,99)),on_time_12ms=float(np.mean(np.array(timings)<=12.)))


def main(k,measure_latency=False,finish_fixed=False,full_latency=False):
    tic = time.monotonic()
    folder = OUT/f"k{k}"
    if not (folder/"screened/summary.json").exists():
        coarse_run(k)
    dev = load_routes("dev")
    if finish_fixed:
        with np.load(folder/"calibration.npz",allow_pickle=False) as stored:
            model = int(stored["order"]),float(stored["ridge"]),stored["covariance"]
            inflation = float(stored["inflation"])
    if measure_latency or full_latency:
        write_json(folder/"latency.json",latency(folder,dev,k,full=full_latency))
        return
    if not finish_fixed:
        model,inflation = select(folder,dev,k)
    data = prepare(dev,k,model,stride=1)
    ids = {key:data[key] for key in ("map_id","route","frame")}
    save_npz(folder/"dev-posterior.npz",protocol_id=PROTOCOL_ID,**ids,mean=data["mean"],
             covariance=data["covariance"]*inflation,weights=data["weights"],noise_w=data["noise_w"])
    if finish_fixed:
        # Convert an already measured adaptive-batch budget to the deployable
        # fixed per-frame budget. Only chunks whose every start converged
        # before the cap can differ. Verify the original artifact first.
        old = json.loads((folder/"summary.json").read_bytes())
        if old.get("budget",{}).get("fixed_steps"):
            return
        previous_budget = {key:val for key,val in LARGE.items() if key != "fixed_steps"}
        if old["budget"] != previous_budget or old["beam_sha256"] != digest(folder/"dev-beams.npz"):
            raise ValueError("Unexpected input run for fixed-budget completion")
        with np.load(folder/"dev-beams.npz",allow_pickle=False) as archive:
            result = {key:archive[key] for key in ("beam","objective","iterations","last_gain","wsr")}
        for i in range(0,len(data["mean"]),12):
            sl = slice(i,i+12)
            if np.max(result["iterations"][sl]) < LARGE["steps"]:
                rerun = solve_panel({key:arr[sl] for key,arr in data.items()},inflation,LARGE)
                for key,arr in rerun.items():
                    result[key][sl] = arr
    else:
        result = solve_panel(data,inflation,LARGE)
    save_npz(folder/"dev-beams.npz",protocol_id=PROTOCOL_ID,**ids,**result)
    summary = aggregate(data["map_id"],data["route"],result["wsr"])
    print(f"K={k} refined full panel: {summary['mean_wsr_bit_s_hz']:.5f}",flush=True)
    keep = (data["frame"] - dev[0].frames[0]) % 17 == 0
    sub = {key:arr[keep] for key,arr in data.items()}
    if finish_fixed and not any(
        np.max(result["iterations"][i:i+12]) < LARGE["steps"] and np.any(keep[i:i+12])
        for i in range(0,len(keep),12)
    ):
        # All check opportunities came from chunks that ran to the full cap
        # previously. Their warm starts and hence their check are unchanged.
        with np.load(folder/"convergence-beams.npz",allow_pickle=False) as stored:
            for key in ids:
                np.testing.assert_array_equal(sub[key],stored[key])
            strong = {key:stored[key] for key in ("beam","objective","iterations","last_gain","wsr")}
    else:
        strong = solve_panel(sub,inflation,CHECK,extra_start=result["beam"][keep])
    save_npz(folder/"convergence-beams.npz",protocol_id=PROTOCOL_ID,**{key:sub[key] for key in ids},**strong)
    delta = strong["wsr"] - result["wsr"][keep]
    conditional_delta = posterior_scores(sub,strong["beam"],inflation) - posterior_scores(sub,result["beam"][keep],inflation)
    previous = json.loads((folder/"screened/summary.json").read_bytes())
    write_json(folder/"summary.json",dict(protocol_id=PROTOCOL_ID,k=k,
        estimator="online shared-port complex AR; train-fitted 10-bin row-phase-aligned residual Gram",
        order=model[0],ridge=model[1],covariance_inflation=inflation,solver="sample-average WMMSE",
        budget=LARGE,actual_draws=LARGE["count"] if inflation else 1,cap_fraction=float(np.mean(result["iterations"]==LARGE["steps"])),
        median_final_max_start_improvement=float(np.median(result["last_gain"])),
        previous_624_wsr=previous["mean_wsr_bit_s_hz"],
        archived_stale_624_wsr=json.loads((ROOT/"results/simulation/sync-reference-dev.json").read_bytes())
                                   ["methods"]["previous_snapshot_wmmse"]["mean_wsr_bit_s_hz"],
        convergence_check=dict(budget=CHECK,warm_start_from_final=True,frames=int(keep.sum()),
            cap_fraction=float(np.mean(strong["iterations"]==CHECK["steps"])),
            true_wsr_change=float(np.mean(delta)), median_absolute_true_wsr_change=float(np.median(abs(delta))),
            common_256_draw_conditional_objective_change=float(np.mean(conditional_delta)),
            common_256_draw_median_conditional_objective_change=float(np.median(conditional_delta))),
        posterior_sha256=digest(folder/"dev-posterior.npz"),calibration_sha256=digest(folder/"calibration.npz"),
        beam_sha256=digest(folder/"dev-beams.npz"),
        wall_seconds=time.monotonic()-tic+(old["wall_seconds"] if finish_fixed else 0.),
        dev_frames=len(data["frame"]),**summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k",type=int,choices=(1,4,8,16,24),required=True)
    parser.add_argument("--latency",action="store_true")
    parser.add_argument("--full-latency",action="store_true",help="Time 624 individual CPU calls, one per development frame")
    parser.add_argument("--finish-fixed",action="store_true",help="Complete earlier adaptive chunks up to the registered fixed cap")
    args = parser.parse_args()
    main(args.k,args.latency,args.finish_fixed,args.full_latency)
