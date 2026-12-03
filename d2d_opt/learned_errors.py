"""Audit complex phase, relative port direction and leakage against the same physical beams."""
import argparse
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import ROOT
from d2d_history.audit import reference_beams
from d2d_history.baseline import write_json
from d2d_history.data import PROTOCOL_ID, load_routes
from d2d_history.spatial_diagnostic import errors


def diagnostics(folder, extra, target):
    with np.load(folder/"dev-posterior.npz") as data:
        mean=data["mean"].astype(complex)
        cov=data["covariance"].astype(complex)
        keys=list(zip(data["map_id"],data["route"],data["frame"] if "frame" in data else data["send_frame"]))
    key_list=[(r.map_id,r.route_id,f) for r in target for f in r.frames]
    if keys!=key_list or extra.keys()!=set(keys):
        raise ValueError("Window identities differ")
    routes={}
    ref=reference_beams()
    start=0
    for route in target:
        ids=[(route.map_id,route.route_id,f) for f in route.frames]
        y=route.h[route.frames].astype(complex)
        stop=start+len(y)
        m,c=mean[start:stop],cov[start:stop]
        v=np.stack([ref[mk,r,f-1] for mk,r,f in ids])
        def summarize(w):
            result=errors(m,y,w,route.noise_w)
            overlap=(y.conj()*m).sum(-1,keepdims=True)
            g=y*np.exp(1j*np.angle(overlap))
            cross=~np.eye(8,dtype=bool)
            result["phase_aligned_norm_mse"]=float((abs(m-g)**2)[:,cross].sum()/(abs(y)**2)[:,cross].sum())
            projected=abs(np.einsum("brti,bti->brt",m,w))**2
            correct=abs(np.einsum("brti,bti->brt",y,w))**2
            risk=np.einsum("bti,brtij,btj->brt",w.conj(),c,w,optimize=True).real.clip(min=0)
            diag=np.arange(8)
            true_I=1+(correct*cross).sum(-1)/route.noise_w
            est_I=1+((projected+risk)*cross).sum(-1)/route.noise_w
            result["posterior_interference_plus_noise_db_mae"]=float(abs(10*np.log10(est_I/true_I)).mean())
            result["posterior_interference_plus_noise_db_bias"]=float((10*np.log10(est_I/true_I)).mean())
            return result
        routes[route.map_id,route.route_id]={"previous_frame_beam":summarize(v),
                                              "fixed_trained_beam":summarize(np.stack([extra[key] for key in ids]))}
        start=stop
    maps={}
    for map_id in sorted({k[0] for k in routes}):
        rows=[d for (m,_),d in routes.items() if m==map_id]
        maps[map_id]={beam:{name:float(np.mean([r[beam][name] for r in rows])) for name in values}
                      for beam,values in rows[0].items()}
    return {beam:{name:float(np.mean([m[beam][name] for m in maps.values()])) for name in values}
            for beam,values in next(iter(maps.values())).items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--beam",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with np.load(a.beam/"frames.npz") as z:
        extra=dict(zip(zip(z["map_id"],z["route"],z["send_frame"]),z["beam"]))
    dev=load_routes("dev")
    table={str(f.relative_to(ROOT)) if f.is_absolute() else str(f):diagnostics(f,extra,dev) for f in a.folders}
    write_json(a.out,dict(protocol=PROTOCOL_ID,beam=str(a.beam),rows=table))
    for path,row in table.items():
        print(path,row["fixed_trained_beam"],flush=True)


if __name__=="__main__":
    main()
