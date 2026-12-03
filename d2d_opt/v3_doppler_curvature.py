"""Test whether fixed-beam interference improvements concentrate on causal port-phase curvature."""
import argparse
import json
from time import perf_counter

import numpy as np

from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from .v3_doppler import OUT,PARENT,complex_read


def scores(encoded,meta):
    rows=complex_read(encoded[...,:192]).reshape(*encoded.shape[:3],24,4).astype(np.complex128)
    i,j=np.triu_indices(4,k=1)
    pair=rows[..., -8:,i]*rows[..., -8:,j].conj()
    # Explicitly collect pairs on the final axis across NumPy versions.
    if pair.shape[-2:]!=(8,6):raise ValueError("Invalid pair/time axes")
    angle=np.angle(pair[...,2:,:]*pair[...,:-2,:]*pair[...,1:-1,:].conj()**2)
    support=(abs(pair[...,2:,:])*abs(pair[...,:-2,:])*abs(pair[...,1:-1,:]))**(1/3)
    link=(abs(angle)*support).sum((-1,-2))/np.maximum(support.sum((-1,-2)),1e-30)
    power=np.exp(2*meta[...,0])*(~np.eye(8,dtype=bool))
    return (link*power).sum((1,2))/np.maximum(power.sum((1,2)),1e-30)


def frame_in_errors(h,w,truth,noise):
    def interference(x):
        q=abs(np.einsum("brtp,btp->brt",x,w,optimize=True))**2
        q[:,np.arange(8),np.arange(8)]=0
        return noise[:,None]+q.sum(-1)
    db=10*np.log10(interference(h)/interference(truth))
    return abs(db).mean(-1)


def run(seed):
    start=perf_counter()
    folder=OUT/f"seed-{seed}"
    with np.load(PARENT/"train.npz") as z:train=scores(z["f"],z["meta"])
    with np.load(PARENT/"dev.npz") as z:
        test=scores(z["f"],z["meta"])
        ids=z["ids"]
    bins=np.quantile(train,[.25,.5,.75])
    idx=np.searchsorted(bins,test)
    routes=load_routes("dev")
    truth=np.concatenate([r.h[r.frames] for r in routes]).astype(np.complex128)
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(keys,ids)
    with np.load(PARENT/f"seed-{seed}/strong-control.npz") as z:beams=z["empirical128"]
    with np.load(folder/"dev-points.npz") as z:
        errors={key:frame_in_errors(z[key],beams,truth,noise) for key in ("neural","stationary","drift_ar","all")}
    rows=[]
    for i in range(4):
        keep=idx==i
        rows.append(dict(quartile=i+1,frames=int(keep.sum()),mean_historical_curvature=float(test[keep].mean()),
                         mean_interference_db_mae={n:float(v[keep].mean()) for n,v in errors.items()}))
    write_json(folder/"curvature.json",dict(seed=seed,train_quartile_edges_radians=bins.tolist(),rows=rows,
        definition="Four-port relative phases: amplitude-weighted absolute second temporal phase difference over all six port pairs and latest eight historical frames, then cross-link power-weighted.",
        score="Mean across eight receivers then frames within each training-defined diagnostic bin; per-map weighting is used in the primary WSR table.",
        seconds=perf_counter()-start))
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    run(p.parse_args().seed)
