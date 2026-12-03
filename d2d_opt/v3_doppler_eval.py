"""Use a drift forecast with the seed-matched neural control's residual rule and WMMSE budget."""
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
from d2d_history.data import load_routes
from d2d_history.spatial_diagnostic import errors,reference_beams
from d2d_history.statistics import paired_maps
from .v3_direction import EPS,aligned
from .v3_direction_control import solve_batch
from .v3_direction_eval import canonical_order,objective
from .v3_doppler import OUT,PARENT,apply_weights,complex_read,load,network,normalized


def predict_data(data,basis,net,col,coef):
    # Replace the supervision slot of the training utility by zeros on every
    # split before inference. Only historical features reach the fitted combiner.
    permitted={k:data[k] for k in ("f","d","meta")}
    permitted["error"]=np.zeros_like(data["d"])
    dr,_,g,prior,rho,_=normalized(permitted,net,basis)
    fitted=prior if col is None else apply_weights(prior,rho,dr,g,col,coef)
    return fitted,rho


def raw_posterior(train,dev,train_pred,dev_pred,neighbor_indices):
    train_est,rho=train_pred
    base=complex_read(train["f"][...,192:200])
    # Use the same residual units and addition order as the registered neural
    # posterior, including the finite precision of its training innovations.
    truth=base/rho+train["error"]
    center=train_est/rho
    clean=aligned(truth,center)-center
    clean*=np.minimum(1.,12/np.maximum(np.linalg.norm(clean,axis=-1,keepdims=True),EPS))
    train_order,_=canonical_order(train["meta"])
    bank=np.take_along_axis(clean.reshape(-1,64,4),train_order[...,None],axis=1)
    dev_order,_=canonical_order(dev["meta"])
    drift,stored_rho=dev_pred
    physical=dev["scale"][...,None]*dev["frame"]
    delta=drift/stored_rho-complex_read(dev["f"][...,192:200])/stored_rho
    mu=dev["mu"]+delta*dev["rho"][...,None]*physical
    residual=np.take_along_axis(bank[neighbor_indices],np.argsort(dev_order,axis=1)[:,None,:,None],axis=2)
    err=residual.reshape(len(mu),64,8,8,4)*(dev["rho"][...,None]*physical)[:,None]
    return mu,err


def source(seed):
    folder=OUT/f"seed-{seed}"
    policy=json.loads((folder/"fit.json").read_bytes())
    if policy["fit_sha256"]!=file_digest(folder/"fit.npz"):raise ValueError("Changed fit")
    tr,btr=load("train")
    de,bde=load("dev")
    net=network(seed)
    with np.load(PARENT/f"seed-{seed}/dev-candidates.npz") as z:
        np.testing.assert_array_equal(de["ids"],z["ids"])
        nearest=z["neighbors"]
    lookup={tuple(row):i for i,row in enumerate(tr["ids"])}
    near=np.array([lookup[tuple(row)] for row in nearest.reshape(-1,3)]).reshape(-1,64)
    with np.load(folder/"fit.npz") as z:coef={k:z[k] for k in z.files}
    return folder,policy,tr,btr,de,bde,net,near,coef


def prepare_variant(seed,variant):
    torch.set_num_threads(2)
    folder,cfg,tr,btr,de,bde,net,near,coefs=source(seed)
    col=cfg["columns"][variant]
    co=coefs[variant]
    a=predict_data(tr,btr,net,col,co)
    b=predict_data(de,bde,net,col,co)
    mean,err=raw_posterior(tr,de,a,b,near)
    np.savez(folder/f"{variant}-posterior.npz",ids=de["ids"],mean=mean,error=err)


def prepare(seed):
    start=perf_counter()
    torch.set_num_threads(2)
    folder,cfg,tr,btr,de,bde,net,near,coef=source(seed)
    previous=PARENT/f"seed-{seed}"
    with np.load(previous/"candidate-beams.npz") as z:
        ids=z["ids"]
        old_beams=z["beam"]
    with np.load(previous/"strong-control.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        control=z["empirical128"]
    np.testing.assert_array_equal(ids,de["ids"])
    ref=reference_beams()
    routes=load_routes("dev")
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(ids,keys)
    rows={}
    fixed={}
    saved={}
    for key in ("neural","stationary","drift_ar","all"):
        col=cfg["columns"].get(key)
        co=coef.get(key)
        pe=predict_data(tr,btr,net,col,co)
        pd=predict_data(de,bde,net,col,co)
        mu,err=raw_posterior(tr,de,pe,pd,near)
        if key==cfg["selected"]:
            np.savez(folder/f"{key}-posterior.npz",ids=ids,mean=mu,error=err)
        diagnostics={}
        choices=[]
        pos=0
        for r in routes:
            fs=r.frames
            sl=slice(pos,pos+len(fs))
            gain=np.sqrt(TX_POWER/r.noise_w)
            latest=np.stack([ref[r.map_id,r.route_id,i-1] for i in fs])
            wt=np.tile(r.weights,(len(fs),1))
            for label,w in (("previous_frame",latest),("fixed_empirical128",control[sl])):
                diag=errors(mu[sl],r.h[fs],w,r.noise_w)
                diagnostics.setdefault(label,[]).append(diag)
            for indices in np.array_split(np.arange(pos,pos+len(fs)),6):
                ww=np.tile(r.weights,(len(indices),1))
                obj,_,_=objective((mu[indices,None]+err[indices])*gain,ww)
                score=obj.evaluate(old_beams[indices]/np.sqrt(TX_POWER),False)
                ix=score.argmax(1)
                w=old_beams[indices,ix]
                choices.extend(score_physical(r.h[r.frames[indices-pos]],w,ww,r.noise_w)[1])
            pos+=len(fs)
        fixed[key]=aggregate(ids[:,0],ids[:,1],np.array(choices))
        rows[key]={label:{name:float(np.mean([d[name] for d in ds])) for name in ds[0]} for label,ds in diagnostics.items()}
        saved[key]=mu
    np.savez(folder/"dev-points.npz",ids=ids,**saved)
    contrasts={key:paired_maps([s["map_wsr"]],fixed["neural"]["map_wsr"]) for key,s in fixed.items()}
    write_json(folder/"point-diagnostics.json",dict(seed=seed,frames=len(ids),selected=cfg["selected"],fixed_candidates=fixed,
               paired_vs_neural=contrasts,projections=rows,seconds=perf_counter()-start,eval_sha256=file_digest(Path(__file__))))
    print(seed,[(k,v["mean_wsr_bit_s_hz"]) for k,v in fixed.items()],rows,flush=True)


def solve(seed,workers,variant):
    start=perf_counter()
    folder=OUT/f"seed-{seed}"
    fit=json.loads((folder/"fit.json").read_bytes())
    variant=fit["selected"] if variant=="selected" else variant
    with np.load(folder/f"{variant}-posterior.npz") as z:
        ids=z["ids"]
        mu=z["mean"]
        err=z["error"].astype(np.complex128)
    routes=load_routes("dev")
    wt=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(ids,keys)
    samples=(mu[:,None]+err)*np.sqrt(TX_POWER/noise)[:,None,None,None,None]
    tasks=[(samples[i:i+12],wt[i:i+12]) for i in range(0,len(ids),12)]
    with ProcessPoolExecutor(workers) as pool:
        parts=[]
        for j,row in enumerate(pool.map(solve_batch,tasks)):
            parts.append(row)
            if j%13==12:print(seed,variant,(j+1)*12,flush=True)
    beams={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    truth=np.concatenate([r.h[r.frames] for r in routes])
    reference=json.loads((PARENT/f"seed-{seed}/strong-control.json").read_bytes())["scores"]
    results={}
    for key,beam in beams.items():
        if beam.ndim!=3:continue
        value=score_physical(truth,beam,wt,noise)[1]
        row=aggregate(ids[:,0],ids[:,1],value)
        comp=paired_maps([row["map_wsr"]],reference[key]["score"]["map_wsr"])
        results[key]=dict(score=row,paired=comp)
    save_npz(folder/f"{variant}-wmmse.npz",ids=ids,**beams)
    write_json(folder/f"{variant}-wmmse.json",dict(seed=seed,variant=variant,frames=len(ids),comparison="Identical high-budget WMMSE and same seed neural center without drift basis",
               gaussian=dict(samples=64,starts=6,steps=320),empirical=dict(samples=64,starts=7,steps=[0,16,64,128]),
               scores=results,seconds=perf_counter()-start,workers=workers,solver_sha256=file_digest(Path(__file__).with_name("v3_direction_control.py"))))
    print(seed,variant,{k:v["paired"]["difference"] for k,v in results.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","prepare-variant","solve"))
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--variant",default="selected")
    a=p.parse_args()
    if a.action=="prepare":prepare(a.seed)
    elif a.action=="prepare-variant":prepare_variant(a.seed,a.variant)
    else:solve(a.seed,a.workers,a.variant)
