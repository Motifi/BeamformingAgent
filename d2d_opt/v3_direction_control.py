"""Gaussian and empirical high-budget WMMSE with the identical neural K24 posterior."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.baseline_refine import LARGE
from d2d_history.baseline_solver import solve
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .portfolio import protected_candidates,top_candidates,conventional
from .v3_direction import DirectionNet,OUT
from .v3_direction_eval import objective,joint_library


def solve_batch(task):
    samples,weights=task
    obj,mu,cov=objective(samples,weights)
    gaussian,value,it,last=solve(mu,cov,weights,**LARGE)
    top=top_candidates(obj,protected_candidates(mu,cov,weights),4)
    starts=np.concatenate([top,conventional(mu),gaussian[:,None]/np.sqrt(TX_POWER)],axis=1)
    out={"gaussian320":gaussian,"gaussian_condition":value,"gaussian_iterations":it,"gaussian_last_gain":last}
    for steps,w,cond in obj.trajectories(starts,[0,16,64,128]):
        out[f"empirical{steps}"]=w
        out[f"condition{steps}"]=cond
    return out


def run(seed,workers):
    start=perf_counter()
    torch.set_num_threads(2)
    folder=OUT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    net=DirectionNet(cfg["features"])
    net.load_state_dict(torch.load(folder/"net.pt",map_location="cpu",weights_only=True))
    net.eval()
    with np.load(OUT/"dev.npz") as z:
        panel={k:z[k] for k in ("f","d","meta","ids","mu","frame","scale","rho")}
    ids=panel["ids"]
    mean,error,_=joint_library(net,panel)
    routes=load_routes("dev")
    wt=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(ids,keys)
    h=(mean[:,None]+error)*np.sqrt(TX_POWER/noise)[:,None,None,None,None]
    tasks=[(h[i:i+12],wt[i:i+12]) for i in range(0,len(ids),12)]
    with ProcessPoolExecutor(workers) as pool:
        parts=[]
        for i,part in enumerate(pool.map(solve_batch,tasks)):
            parts.append(part)
            if i%13==12:print(seed,(i+1)*12,flush=True)
    beams={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    truth=np.concatenate([r.h[r.frames] for r in routes])
    method=json.loads((folder/"development.json").read_bytes())["scores"]
    results={}
    for k,w in beams.items():
        if w.ndim==3:
            score=score_physical(truth,w,wt,noise)[1]
            v=aggregate(ids[:,0],ids[:,1],score)
            refs={s:paired_maps([v["map_wsr"]],method[s]["map_wsr"]) for s in ("control","v2_ranked","union_combined","new_joint")}
            results[k]=dict(score=v,paired=refs)
    save_npz(folder/"strong-control.npz",ids=ids,**beams)
    write_json(folder/"strong-control.json",dict(seed=seed,frames=len(ids),training_network_sha256=cfg["net_sha256"],
        input="24 physical CSI frames; same fitted mean and 64 joint training-route innovations as learned candidate set",
        gaussian=dict(**LARGE,starts=6),empirical=dict(count=64,starts=7,steps=[0,16,64,128],warm="Gaussian 320"),
        workers=workers,seconds=perf_counter()-start,source_sha256=file_digest(Path(__file__)),scores=results))
    print(seed,{k:v["score"]["mean_wsr_bit_s_hz"] for k,v in results.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    run(a.seed,a.workers)
