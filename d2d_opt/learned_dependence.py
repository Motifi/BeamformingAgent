"""Test development residual dependence across interferers entering the same receiver."""
import argparse
from pathlib import Path

import numpy as np

from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from d2d_opt.predict_risk import phase_residual


def pair_means(values):
    ids=[(r,t) for r in range(8) for t in range(8) if r!=t]
    a=np.stack([values[:,r,t] for r,t in ids],axis=1)
    a-=a.mean(0)
    norm=np.linalg.norm(a,axis=0)
    z=a/np.maximum(norm,1e-12)
    corr=z.T@z
    pairs={"same_rx":[],"same_tx":[],"disjoint":[]}
    for i,(r,t) in enumerate(ids):
        for j,(v,u) in enumerate(ids[:i]):
            if norm[i]<=1e-8 or norm[j]<=1e-8:
                continue
            family="same_rx" if r==v else "same_tx" if t==u else "disjoint"
            pairs[family].append(corr[i,j])
    return {key:float(np.mean(x)) for key,x in pairs.items()}


def run(posterior,frames,dest):
    with np.load(posterior) as z:
        mu,cov=z["mean"],z["covariance"]
        keys=list(zip(z["map_id"],z["route"],z["frame"] if "frame" in z else z["send_frame"]))
    with np.load(frames) as z:
        w=z["beam"]
        ids=list(zip(z["map_id"],z["route"],z["send_frame"]))
    assert ids==keys
    routes=load_routes("dev")
    assert keys==[(r.map_id,r.route_id,f) for r in routes for f in r.frames]
    rows={}
    pos=0
    for r in routes:
        ix=slice(pos,pos+len(r.frames))
        error=phase_residual(mu[ix],r.h[r.frames]).astype(complex)
        total=abs(error)**2
        scale=np.trace(cov[ix],axis1=-2,axis2=-1).real
        ratio=np.log1p(total.sum(-1)/np.maximum(scale,1e-35))
        proj=abs(np.einsum("frtp,ftp->frt",error,w[ix]))**2
        var=np.einsum("fti,frtij,ftj->frt",w[ix].conj(),cov[ix],w[ix],optimize=True).real
        leak=np.log1p(proj/(r.noise_w+var.clip(min=0)))
        rows[r.map_id,r.route_id]={"energy":pair_means(ratio),"beam_projection":pair_means(leak)}
        pos+=len(r.frames)
    maps={}
    for m in sorted({key[0] for key in rows}):
        part=[s for (i,_),s in rows.items() if i==m]
        maps[str(m)]={label:{key:float(np.mean([s[label][key] for s in part])) for key in values}
                      for label,values in part[0].items()}
    score={label:{key:float(np.mean([m[label][key] for m in maps.values()])) for key in values}
           for label,values in next(iter(maps.values())).items()}
    write_json(dest,dict(development_frames=len(keys),beam_source=str(frames),posterior_source=str(posterior),
                         definition="Within-route Pearson correlation of log1p uncertainty-standardized aligned error energies. Equal link pairs per family, route, then map. Temporal correlation is retained, so this is a descriptive diagnostic.",by_map=maps,score=score))
    print(score)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("posterior",type=Path)
    p.add_argument("frames",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.posterior,a.frames,a.out)
