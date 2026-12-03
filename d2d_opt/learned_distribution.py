"""Compare conditional moment and empirical rate predictions on exactly the same beams."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from d2d_beamforming.simulation import ROOT
from d2d_history.baseline import batch,write_json
from d2d_history.data import load_routes
from .predict_risk import conditioning


def power(h,w):
    return abs(np.einsum("...rti,...ti->...rt",h,w))**2


def metrics(pred_rate,real_rate,pred_db,real_db,weights):
    diff=pred_rate-real_rate
    return dict(weighted_rate_mae=float(abs((diff*weights).sum(-1)).mean()),
                per_rx_rate_mae=float(abs(diff).mean()),rate_bias=float((diff*weights).sum(-1).mean()),
                interference_db_mae=float(abs(pred_db-real_db).mean()),
                interference_db_bias=float((pred_db-real_db).mean()))


def run(folder):
    cfg=json.loads((folder/"config.json").read_bytes())
    k=cfg["history"]
    base=ROOT/"results/optimization-v2"
    if k==8:
        method="k8-residual-transfer"
        risk_root=base/"empirical-risk-transfer-k8"
        params=("fb",4,1e-5)
    else:
        method=f"k{k}-multiscale-2.0-1e-05-backtest-risk"
        risk_root=base/f"empirical-risk-k{k}"
        params=("multiscale",2.,1e-5)
    summaries=[json.loads(p.read_bytes()) for p in risk_root.glob("dev*-steps64/summary.json")]
    spec=max(summaries,key=lambda row:row["methods"]["64"]["mean_wsr_bit_s_hz"])
    with np.load(risk_root/"train-residuals.npz") as a:
        residual=a["residual"]
    with np.load(base/"prediction"/method/"dev-posterior.npz") as p:
        point=p["mean"]
        keys=list(zip(p["map_id"],p["route"],p["frame"]))
    with np.load(folder/"dev-posterior.npz") as p:
        mean,cov=p["mean"],p["covariance"]
        assert keys==list(zip(p["map_id"],p["route"],p["send_frame"]))
    with np.load(folder/"frames.npz") as p:
        beam=p["beam"]
        assert keys==list(zip(p["map_id"],p["route"],p["send_frame"]))
    count=spec["draws"]
    u=qmc.Sobol(64,scramble=True,seed=71032).random_base2(int(np.log2(count))).reshape(count,8,8)
    uid=(u*residual.shape[1]).astype(int)
    diagonal=np.arange(8)
    cross=~np.eye(8,dtype=bool)
    rows={}
    projected_errors=[]
    j=0
    for route in load_routes("dev"):
        n=len(route.frames)
        ix=slice(j,j+n)
        assert keys[ix]==[(route.map_id,route.route_id,f) for f in route.frames]
        group,ramp,scale=conditioning(batch(route,k,route.frames),params)
        p=point[ix]
        z=p*ramp.conj()
        anchor=np.take_along_axis(z,abs(z).argmax(-1)[...,None],axis=-1)
        factor=ramp*np.exp(1j*np.angle(anchor))*np.sqrt(scale)[...,None]
        sampled=p[:,None]+residual[group[:,None],uid[None]]*factor[:,None]*spec["amplitude"]
        actual=power(route.h[route.frames],beam[ix])/route.noise_w
        true_i=1+(actual*cross).sum(-1)
        true_rate=np.log2(1+actual[:,diagonal,diagonal]/true_i)
        sample=power(sampled,beam[ix,None])/route.noise_w
        si=1+(sample*cross).sum(-1)
        sr=np.log2(1+sample[:,:,diagonal,diagonal]/si)
        powm=power(mean[ix],beam[ix])/route.noise_w
        var=np.einsum("bti,brtij,btj->brt",beam[ix].conj(),cov[ix],beam[ix],optimize=True).real.clip(min=0)/route.noise_w
        truth=route.h[route.frames]
        phase=np.exp(1j*np.angle((truth.conj()*mean[ix]).sum(-1,keepdims=True)))
        residual_projection=power(truth*phase-mean[ix],beam[ix])/route.noise_w
        valid=(var>1e-6)&cross&(abs(truth).sum(-1)>0)
        projected_errors.append(residual_projection[valid]/var[valid])
        mi=1+((powm+var)*cross).sum(-1)
        mr=np.log2(1+powm[:,diagonal,diagonal]/(mi+var[:,diagonal,diagonal]))
        di=10*np.log10(true_i)
        rows[route.map_id,route.route_id]={
            "learned_moment":metrics(mr,true_rate,10*np.log10(mi),di,route.weights),
            "empirical_sample_mean_log":metrics(sr.mean(1),true_rate,(10*np.log10(si)).mean(1),di,route.weights)}
        j+=n
    maps={}
    for m in sorted({key[0] for key in rows}):
        sub=[r for (i,_),r in rows.items() if i==m]
        maps[str(m)]={method:{key:float(np.mean([r[method][key] for r in sub])) for key in vals}
                      for method,vals in sub[0].items()}
    out={method:{key:float(np.mean([m[method][key] for m in maps.values()])) for key in vals}
         for method,vals in next(iter(maps.values())).items()}
    pooled=np.concatenate(projected_errors)
    empirical=np.quantile(pooled,[.5,.95,.99])
    tail=dict(nonzero_panel_link_count=len(pooled),normalization="phase-aligned projected error power divided by learned projected variance, cross links with variance >1e-6 noise",
              pooled_quantiles_50_95_99=empirical.tolist(),pooled_99_over_50=float(empirical[-1]/empirical[0]),
              proper_complex_gaussian_99_over_50=float(np.log(100)/np.log(2)))
    write_json(folder/"conditional-score-audit.json",dict(k=k,frames=len(keys),map=maps,mean=out,tail=tail,
               empirical_draws=count,empirical_amplitude=spec["amplitude"],source="fixed learned beams"))
    print(out,tail)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
