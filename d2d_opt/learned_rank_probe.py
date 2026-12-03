"""Measure ranking headroom on developer-only beams using an explicitly offline oracle."""
import argparse
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from .portfolio import protected_candidates, conventional


def run(folder):
    with np.load(folder/"dev-posterior.npz") as z:
        mu,cov=z["mean"],z["covariance"]
        keys=list(zip(z["map_id"],z["route"],z["send_frame"]))
    dev=load_routes("dev")
    ids=[]
    all_scores=[]
    top_scores=[]
    moments=[]
    pruned=[]
    j=0
    diag=np.arange(8)
    for route in dev:
        for fs in np.array_split(route.frames,7):
            history_keys=[(route.map_id,route.route_id,f) for f in fs]
            assert keys[j:j+len(fs)]==history_keys
            ids.extend(history_keys)
            scale=np.sqrt(TX_POWER/route.noise_w)
            pred=(mu[j:j+len(fs)]*scale).astype(complex)
            q=(cov[j:j+len(fs)]*scale**2).astype(complex)
            w=route.weights
            candidates=np.concatenate([protected_candidates(pred,q,np.broadcast_to(w,(len(fs),8))),conventional(pred)],axis=1)
            pn=abs(np.einsum("brti,bsti->bsrt",pred,candidates))**2
            noise=np.einsum("bsti,brtij,bstj->bsrt",candidates.conj(),q,candidates,optimize=True).real.clip(min=0)
            sig=pn[:,:,diag,diag]
            denom=(1+(pn+noise).sum(-1)-sig).clip(min=1)
            surrogate=(w*np.log2(1+sig/denom)).sum(-1)
            truth=route.h[fs]*scale
            pg=abs(np.einsum("brti,bsti->bsrt",truth,candidates))**2
            signal=pg[:,:,diag,diag]
            actual=(w*np.log2(1+signal/(1+pg.sum(-1)-signal).clip(min=1))).sum(-1)
            order=np.argsort(-surrogate,axis=1)
            ranked=np.take_along_axis(actual,order,axis=1)
            moments.extend(ranked[:,0])
            top_scores.extend(ranked[:,:4].max(1))
            pruned.extend(ranked[:,:24].max(1))
            all_scores.extend(actual.max(1))
            j+=len(fs)
    m,r,_=np.array(ids).T
    summary={key:aggregate(m,r,np.asarray(v))["mean_wsr_bit_s_hz"] for key,v in (
        ("moment_first",moments),("offline_best_top4",top_scores),("offline_best_top24",pruned),("offline_best_all",all_scores))}
    summary.update(panel="registered development 624 frames",candidate_count=422,refinement_iterations=0)
    write_json(folder/"ranking-probe.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
