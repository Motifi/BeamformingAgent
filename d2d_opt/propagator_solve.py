"""Evaluate a frozen train-fitted propagation correction with the identical high-budget WMMSE."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
import numpy as np
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,TX_POWER,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_doppler_control import solve_batch


OUT=ROOT/"results/optimization-v3/propagator"
CTRL=ROOT/"results/optimization-v3/doppler/scenario-control/seed-0"


def run(workers,seed=0):
    folder=OUT if seed==0 else OUT/f"seed-{seed}"
    ctrl=CTRL.parent/f"seed-{seed}"
    t=perf_counter();cfg=json.loads((OUT/"fit.json").read_bytes())
    with np.load(ctrl/"posterior.npz") as z:ids=z["ids"];old=z["samples"];weight=z["weights"]
    if file_digest(ctrl/"posterior.npz")!=json.loads((ctrl/"posterior.json").read_bytes())["sha256"]:
        raise ValueError("Changed frozen baseline posterior")
    with np.load(folder/"dev-centers.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        delta=z[cfg["selected"]]-z["base"]
    cases=old+delta[:,None]
    # Keep exactly the same innovations, initializers, starts, convergence checks and draw count.
    tasks=[(cases[i:i+12],weight[i:i+12]) for i in range(0,len(ids),12)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts=[]
        for i,(o,_) in enumerate(pool.map(solve_batch,tasks)):
            parts.append(o)
            if (i+1)%13==0:print("WMMSE",12*(i+1),len(ids),round(perf_counter()-t,1),flush=True)
    routes=load_routes("dev")
    actual=np.concatenate([r.h[r.frames] for r in routes])
    weights=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    keys=np.asarray([(r.map_id,r.route_id,s) for r in routes for s in r.frames])
    np.testing.assert_array_equal(ids,keys)
    report={};arrays=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2])
    for m in ("gaussian320","empirical0","empirical16","empirical64","empirical128","empirical256"):
        w=np.concatenate([a[m] for a in parts])
        ws=score_physical(actual,w,weights,noise)[1]
        with np.load(ctrl/(m+".npz")) as z:
            np.testing.assert_array_equal(keys,np.stack([z[k] for k in ("map_id","route","frame")],-1))
            np.testing.assert_allclose(z["wsr"],score_physical(actual,z["beam"],weights,noise)[1],rtol=1e-10)
            baseline=aggregate(ids[:,0],ids[:,1],z["wsr"]);w0=z["beam"]
        full=aggregate(ids[:,0],ids[:,1],ws)
        power=float(abs((abs(w)**2).sum(-1)-TX_POWER).max())
        if power>1e-10:raise ValueError(power)
        report[m]=dict(score=full,control=baseline,paired=paired_maps([full["map_wsr"]],baseline["map_wsr"]),max_tx_power_error_w=power)
        arrays[m+"_beam"]=w;arrays[m+"_wsr"]=ws
    replay,_=solve_batch((old[:4],weight[:4]))
    with np.load(ctrl/"empirical256.npz") as z:
        no_change=float(abs(score_physical(actual[:4],replay["empirical256"],weights[:4],noise[:4])[1]-z["wsr"][:4]).max())
    save_npz(folder/"dev-wmmse.npz",**arrays)
    write_json(folder/"dev-wmmse.json",dict(seed=seed,selected=cfg["selected"],frames=len(ids),workers=workers,seconds=perf_counter()-t,
               no_change_max_replay_wsr_difference=no_change,baseline_posterior_sha256=file_digest(ctrl/"posterior.npz"),
               source_sha256=file_digest(Path(__file__)),solver_sha256=file_digest(Path(__file__).with_name("v3_doppler_control.py")),
               only_change="Add the fitted tangent correction to every draw; unchanged 64 shape50 innovations and complete 320/256 iteration solver.",results=report))
    print("complete",{k:(v["score"]["mean_wsr_bit_s_hz"],v["paired"]["difference"]) for k,v in report.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--seed",type=int,choices=[0,1,2],default=0);args=p.parse_args();run(args.workers,args.seed)
