"""Extend the frozen shape50 fused-posterior WMMSE to 512 and 1024 updates on development."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[v]="1"

import numpy as np

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .portfolio import ConditionalObjective,conventional,protected_candidates,top_candidates
from .v3_doppler_control import OUT as BASE


OUT=BASE/"extended"
SQRT=np.sqrt(TX_POWER)


def worker(job):
    mode,path,contract,samples,weights,prior,cond256,gauss,repeat=job
    if path.exists():
        with np.load(path) as z:
            if str(z["contract"])!=contract:raise ValueError("Batch checkpoint uses another posterior or solver")
        return str(path)
    start=perf_counter()
    mu=samples.mean(1)
    err=samples-mu[:,None]
    cov=np.einsum("bsrti,bsrtj->brtij",err.conj(),err,optimize=True)/len(samples[0])
    obj=ConditionalObjective(mu,cov,weights,64,samples=samples)
    result={}
    if mode=="winner":
        verify=obj.evaluate(prior[:,None]/SQRT,False)[:,0]
        np.testing.assert_allclose(verify,cond256,rtol=2e-10,atol=1e-8)
        for step,w,c in obj.trajectories(prior[:,None]/SQRT,[256,768]):
            mark=256+step
            result[f"beam{mark}"]=w
            result[f"condition{mark}"]=c
            result[f"work{mark}"]=perf_counter()-start
    else:
        top=top_candidates(obj,protected_candidates(mu,cov,weights),4)
        starts=np.concatenate([top,conventional(mu),gauss[:,None]/SQRT],axis=1)
        _,all256,vals=next(obj.trajectories(starts,[256],all_starts=True))
        best=vals.argmax(1)
        i=np.arange(len(vals))
        np.testing.assert_allclose(vals[i,best],cond256,rtol=3e-10,atol=1e-8)
        project=lambda a:(a[..., :,None]*a[...,None,:].conj())/TX_POWER
        mismatch=np.max(abs(project(all256[i,best])-project(prior)))
        if mismatch>1e-5:raise AssertionError(f"256-step winning beam differs: {mismatch}")
        other=np.tile(np.arange(7),(len(best),1))[np.arange(7)[None,:]!=best[:,None]].reshape(len(best),6)
        result.update(beam256=all256,all_condition256=vals,winner256=best,projector_replay_max=mismatch,
                      replay_work=perf_counter()-start)
        with np.load(repeat) as cache:
            fixed={k:cache[k] for k in ("beam512","beam1024","condition512","condition1024")}
        for step,beams,scores in obj.trajectories(all256[i[:,None],other]/SQRT,[256,768],all_starts=True):
            mark=256+step
            complete=np.empty_like(all256)
            condition=np.empty_like(vals)
            complete[i[:,None],other]=beams
            condition[i[:,None],other]=scores
            complete[i,best]=fixed[f"beam{mark}"]
            condition[i,best]=fixed[f"condition{mark}"]
            pick=condition.argmax(1)
            result[f"all_beam{mark}"]=complete
            result[f"all_condition{mark}"]=condition
            result[f"winner{mark}"]=pick
            result[f"beam{mark}"]=complete[i,pick]
            result[f"condition{mark}"]=condition[i,pick]
            result[f"work{mark}"]=perf_counter()-start
    save_npz(path,contract=contract,worker_seconds=perf_counter()-start,**result)
    return str(path)


def run(seed,mode,workers):
    start=perf_counter()
    original=BASE/f"seed-{seed}"
    folder=OUT/f"seed-{seed}"
    chunks=folder/"chunks"
    chunks.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((original/"posterior.json").read_bytes())
    if file_digest(original/"posterior.npz")!=receipt["sha256"]:raise ValueError("Changed posterior")
    for p in ("d2d_opt/portfolio.py","d2d_history/baseline_solver.py"):
        if file_digest(Path(__file__).parents[1]/p)!=receipt["inputs_sha256"][p]:raise ValueError("Changed WMMSE solver")
    with np.load(original/"posterior.npz") as z:ids,weights,samples=(z[k] for k in ("ids","weights","samples"))
    with np.load(original/"empirical256.npz") as z:
        np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],axis=-1))
        previous=z["beam"]
    with np.load(original/"convergence.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        cond256=z["condition256"]
    with np.load(original/"gaussian320.npz") as z:
        np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],axis=-1))
        gauss=z["beam"]
    source_hash=file_digest(Path(__file__))
    checks=[f"{k}:{file_digest(original/k)}" for k in ("empirical256.npz","convergence.npz","gaussian320.npz")]
    contract=":".join([mode,str(seed),receipt["sha256"],source_hash,*checks])
    jobs=[]
    for i in range(0,len(ids),12):
        sl=slice(i,i+12)
        path=chunks/f"{mode}-{i:04d}.npz"
        prior=chunks/f"winner-{i:04d}.npz"
        jobs.append((mode,path,contract,samples[sl],weights[sl],previous[sl],cond256[sl],gauss[sl],prior))
    fresh=sum(not j[1].exists() for j in jobs)
    with ProcessPoolExecutor(workers) as pool:
        paths=[]
        for j,p in enumerate(pool.map(worker,jobs)):
            paths.append(Path(p))
            if j%13==12:print(seed,mode,(j+1)*12,flush=True)
    with np.load(paths[0]) as z:fields=[k for k in z.files if k!="contract"]
    data={k:[] for k in fields}
    for p in paths:
        with np.load(p) as z:
            for k in fields:data[k].append(z[k])
    rows={k:np.concatenate(v) if v[0].ndim!=0 else np.asarray(v) for k,v in data.items()}
    routes=load_routes("dev")
    np.testing.assert_array_equal(ids,[(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    actual=np.concatenate([r.h[r.frames] for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    wt=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    base_score=aggregate(ids[:,0],ids[:,1],score_physical(actual,previous,wt,noise)[1])
    totals={}
    conv={}
    conditions=cond256
    for mark in (512,1024):
        beam=rows[f"beam{mark}"]
        wsr=score_physical(actual,beam,wt,noise)[1]
        score=aggregate(ids[:,0],ids[:,1],wsr)
        totals[mark]=score
        cond=rows[f"condition{mark}"]
        diff=cond-conditions
        if diff.min() < -1e-8:raise ValueError("Conditional WSR decreased")
        conv[mark]=dict(mean_conditional=float(cond.mean()),conditional_gain=float(diff.mean()),
              max_conditional_gain=float(diff.max()),real_over_256=paired_maps([score["map_wsr"]],base_score["map_wsr"]))
        conditions=cond
        save_npz(folder/f"{mode}-{mark}.npz",map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=beam,wsr=wsr,conditional=cond)
    detail={}
    if mode=="all7":
        detail=dict(max_projector_error_replay256=float(rows["projector_replay_max"].max()),
                    changed_start_512=int((rows["winner512"]!=rows["winner256"]).sum()),
                    changed_start_1024=int((rows["winner1024"]!=rows["winner256"]).sum()),
                    replay_worker_seconds=float(rows["replay_work"].sum()))
        save_npz(folder/"all-starts.npz",ids=ids,**{k:v for k,v in rows.items() if k.startswith("all_") or k.startswith("winner") or k=="beam256"})
    write_json(folder/f"{mode}.json",dict(protocol=PROTOCOL_ID,seed=seed,mode=mode,frames=len(ids),workers=workers,
         fresh_batches=fresh,total_batches=len(jobs),posterior_sha256=receipt["sha256"],source_sha256=source_hash,
         costs=dict(execution_wall_seconds=perf_counter()-start,worker_seconds_to_512=float(rows["work512"].sum()),
                    worker_seconds_to_1024=float(rows["work1024"].sum())),
         scores=totals,convergence=conv,**detail))
    print(seed,mode,{k:v["mean_wsr_bit_s_hz"] for k,v in totals.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    parser.add_argument("--mode",choices=("winner","all7","both"),default="both")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    for mode in (("winner","all7") if args.mode=="both" else (args.mode,)):run(args.seed,mode,args.workers)
