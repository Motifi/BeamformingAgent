"""Strong WMMSE on the exact frozen center and shape50 innovations used by v3_scenarios."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.baseline_refine import LARGE
from d2d_history.baseline_solver import solve
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .portfolio import ConditionalObjective,conventional,protected_candidates,top_candidates


OUT=ROOT/"results/optimization-v3/doppler/scenario-control"
OLD=ROOT/"results/optimization-v2"
V3=ROOT/"results/optimization-v3"
MODEL="hidden-multiscale-implicit-t1024-k24"
MARKS=(0,16,64,128,256)


def prepare(seed,folder,routes):
    from .v3_direction_api import JointDirections
    from .v3_doppler_api import DopplerPoint
    from .v3_local_risk_api import recolor_innovations
    from .v3_spatial_modes import phase_align,predict_modes
    import torch
    start=perf_counter()
    joint=JointDirections(seed)
    doppler=DopplerPoint(seed)
    torch.set_num_threads(1)
    source=OLD/f"rank-transfer-{MODEL}/seed-{seed}/hidden-decoded.npz"
    with np.load(source) as z:
        xall,weight,ids=(z[k] for k in ("history_norm","weights","ids"))
    rows=[]
    pos=0
    for r in routes:
        for fs in np.array_split(r.frames,10):
            sl=slice(pos,pos+len(fs))
            pos=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            x=xall[sl]
            gain=np.sqrt(TX_POWER/r.noise_w)
            point,errors=joint.posterior(x,noise_w=r.noise_w,normalized=True)
            point*=gain
            errors*=gain
            dop=phase_align(doppler(x,noise_w=r.noise_w,normalized=True)*gain,point)
            weak=phase_align(predict_modes(x),point)
            mid=.5*dop+.25*(point+weak)
            local=recolor_innovations(x,mid,errors,history_normalized=True,posterior_normalized=True,method="shape50")
            rows.append(mid[:,None]+local)
    if pos!=624:raise ValueError("Expected 624 registered development frames")
    samples=np.concatenate(rows)
    path=folder/"posterior.npz"
    np.savez(path,ids=ids,weights=weight.astype(float),samples=samples)
    inputs=[source,V3/f"doppler/seed-{seed}/fit.npz",V3/f"directions/seed-{seed}/net.pt",V3/"directions/train.npz"]
    modules=["v3_scenarios.py","v3_doppler_api.py","v3_doppler.py","v3_doppler_eval.py","v3_direction_api.py",
             "v3_direction.py","v3_direction_eval.py","v3_local_risk_api.py","v3_local_risk.py","v3_spatial_modes.py",
             "portfolio.py","v3_doppler_control.py"]
    inputs.extend(Path(__file__).parent/k for k in modules)
    inputs.extend([ROOT/"d2d_history/baseline_solver.py",ROOT/"d2d_beamforming/metrics.py"])
    write_json(folder/"posterior.json",dict(protocol=PROTOCOL_ID,seed=seed,frames=pos,
        center="0.5 * DopplerPoint + 0.25 * (JointDirections point + weak spatial modes), both phase-aligned to JointDirections",
        innovation="64 original JointDirections matched training-route draws, recolored by per-link eight-prefix shape50; noise normalized",
        seconds=perf_counter()-start,sha256=file_digest(path),
        inputs_sha256={f.relative_to(ROOT).as_posix():file_digest(f) for f in inputs}))
    return ids,weight.astype(float),samples


def solve_batch(task):
    samples,weights=task
    t=perf_counter()
    mean=samples.mean(1)
    delta=samples-mean[:,None]
    cov=np.einsum("bsrti,bsrtj->brtij",delta.conj(),delta,optimize=True)/64
    gaussian,gaussian_score,iterations,gain=solve(mean,cov,weights,**LARGE)
    timing={"gaussian320":perf_counter()-t}
    out=dict(gaussian320=gaussian,gaussian_condition=gaussian_score,gaussian_iterations=iterations,gaussian_last_gain=gain)
    obj=ConditionalObjective(mean,cov,weights,64,samples=samples)
    protected=top_candidates(obj,protected_candidates(mean,cov,weights),4)
    starts=np.concatenate([protected,conventional(mean),gaussian[:,None]/np.sqrt(TX_POWER)],axis=1)
    for k,w,condition in obj.trajectories(starts,MARKS):
        out[f"empirical{k}"]=w
        out[f"condition{k}"]=condition
        timing[f"empirical{k}"]=perf_counter()-t-timing["gaussian320"]
    return out,timing


def run(seed,workers,reuse):
    started=perf_counter()
    folder=OUT/f"seed-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    routes=load_routes("dev")
    if reuse:
        receipt=json.loads((folder/"posterior.json").read_bytes())
        if file_digest(folder/"posterior.npz")!=receipt["sha256"]:raise ValueError("Fitted posterior hash changed")
        for f,v in receipt["inputs_sha256"].items():
            if file_digest(ROOT/f)!=v:raise ValueError(f"Source or trained inputs changed: {f}")
        with np.load(folder/"posterior.npz") as z:ids,wt,samples=(z[k] for k in ("ids","weights","samples"))
    else:
        ids,wt,samples=prepare(seed,folder,routes)
    prep_time=perf_counter()-started
    jobs=[(samples[i:i+12],wt[i:i+12]) for i in range(0,len(ids),12)]
    parts=[]
    costs=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(row,times) in enumerate(pool.map(solve_batch,jobs)):
            parts.append(row)
            costs.append(times)
            if i%13==12:print(seed,(i+1)*12,flush=True)
    solve_time=perf_counter()-started-prep_time
    values={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(keys,ids)
    truth=np.concatenate([r.h[r.frames] for r in routes])
    weights=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    records={}
    for key in ("gaussian320",*[f"empirical{k}" for k in MARKS]):
        w=values[key]
        rate=score_physical(truth,w,weights,noise)[1]
        records[key]=aggregate(ids[:,0],ids[:,1],rate)
        save_npz(folder/f"{key}.npz",map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=w,wsr=rate)
    cond={k:values[f"condition{k}"] for k in MARKS}
    improvements={}
    for a,b in zip(MARKS[:-1],MARKS[1:]):
        diff=cond[b]-cond[a]
        if diff.min() < -1e-8:raise ValueError("Conditional WMMSE objective decreased")
        improvements[f"{a}_to_{b}"]=dict(condition_mean=float(diff.mean()),condition_max=float(diff.max()),
             real_paired=paired_maps([records[f"empirical{b}"]["map_wsr"]],records[f"empirical{a}"]["map_wsr"]))
    save_npz(folder/"convergence.npz",ids=ids,**{k:v for k,v in values.items() if v.ndim!=3})
    cost={key:float(sum(c[key] for c in costs)) for key in costs[0]}
    write_json(folder/"summary.json",dict(protocol=PROTOCOL_ID,seed=seed,frames=len(ids),samples=64,gaussian=LARGE,
            empirical_starts=7,empirical_marks=MARKS,empirical="All seven starts continue through all 256 updates.",
            scores=records,convergence=improvements,workers=workers,initialization_and_posterior_wall_seconds=prep_time,
            solve_wall_seconds=solve_time,worker_seconds_sum=cost,
            worker_cost_scope="Gaussian fixed 320 and empirical cumulative time for pruning and 7 starts to each mark, summed across batches.",
            total_wall_seconds=perf_counter()-started))
    print(seed,{k:v["mean_wsr_bit_s_hz"] for k,v in records.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--reuse-posterior",action="store_true")
    a=p.parse_args()
    run(a.seed,a.workers,a.reuse_posterior)
