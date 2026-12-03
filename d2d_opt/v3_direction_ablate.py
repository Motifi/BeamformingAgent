"""Isolate the mean and cross-link dependence on the exact same 76 development beams."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .portfolio import conventional,protected_candidates,top_candidates
from .v3_direction import OUT,DirectionNet
from .v3_direction_eval import joint_library,objective


def independent(errors):
    """Each link retains the same finite multiset and loses its joint sample label."""
    count=errors.shape[1]
    rng=np.random.default_rng(90421)
    perm=np.stack([rng.permutation(count) for _ in range(64)],-1).reshape(count,8,8)
    return np.take_along_axis(errors,perm[None,...,None],axis=1)


def run(seed,convergence):
    start=perf_counter()
    torch.set_num_threads(2)
    folder=OUT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    with np.load(folder/"candidate-beams.npz") as z:
        beams=z["beam"]
        ids=z["ids"]
    with np.load(folder/"dev-candidates.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        truth=z["true_wsr"].astype(float)
        former=z["causal_scores"]
    with np.load(OUT/"dev.npz") as z:
        panel={k:z[k] for k in ("f","d","mu","meta","ids","rho","frame","scale")}
    np.testing.assert_array_equal(panel["ids"],ids)
    rows={}
    conv={}
    conv_ids=[]
    for trained in (False,True):
        net=DirectionNet(cfg["features"])
        if trained:
            net.load_state_dict(torch.load(folder/"net.pt",weights_only=True,map_location="cpu"))
        net.eval()
        mean,err,_=joint_library(net,panel)
        prefix="neural" if trained else "multiscale"
        sources={"odd_joint":err[:,1::2],"odd_independent":independent(err[:,1::2]),
                 "64_joint":err,"64_independent":independent(err)}
        offset=0
        for route in load_routes("dev"):
            gain=np.sqrt(TX_POWER/route.noise_w)
            for fs in np.array_split(route.frames,6):
                sl=slice(offset,offset+len(fs))
                offset=sl.stop
                wt=np.tile(route.weights,(len(fs),1))
                m=mean[sl]*gain
                for tag,errors in sources.items():
                    samples=m[:,None]+errors[sl]*gain
                    obj,_,_=objective(samples,wt)
                    score=obj.evaluate(beams[sl]/np.sqrt(TX_POWER),False)
                    if trained and tag=="odd_joint":
                        np.testing.assert_allclose(score,former[sl,:,0],rtol=5e-7,atol=5e-6)
                    for count in (40,76):
                        idx=score[:,:count].argmax(1)
                        rows.setdefault(f"{prefix}_{tag}_{count}",[]).extend(truth[sl][np.arange(len(fs)),idx])
                    if convergence and trained and tag=="64_joint":
                        take=np.where((fs-25)%7==0)[0]
                        if not len(take):continue
                        conv_ids.extend(panel["ids"][sl][take])
                        # Conditional maximizers over the whole existing causal pool offer
                        # additional warm starts to a higher-budget same-information WMMSE.
                        obj2,mu,cov=objective(samples[take],wt[take])
                        selected=score[take].argsort(1)[:,-4:]
                        extra=beams[sl][take][np.arange(len(take))[:,None],selected]/np.sqrt(TX_POWER)
                        top=top_candidates(obj2,protected_candidates(mu,cov,wt[take]),4)
                        starts=np.concatenate([top,conventional(mu),extra],axis=1)
                        for n,w,conditional in obj2.trajectories(starts,[32,64,128,256,512]):
                            actual=score_physical(route.h[fs[take]],w,wt[take],route.noise_w)[1]
                            conv.setdefault(n,[]).append(np.stack([actual,conditional],axis=1))
    totals={k:aggregate(ids[:,0],ids[:,1],np.array(v)) for k,v in rows.items()}
    contrasts={}
    for n in (40,76):
        for family in ("multiscale","neural"):
            for draw in ("odd","64"):
                a=f"{family}_{draw}_joint_{n}"
                b=f"{family}_{draw}_independent_{n}"
                contrasts[f"{a}_minus_independent"]=paired_maps([totals[a]["map_wsr"]],totals[b]["map_wsr"])
        for draw in ("odd","64"):
            for tag in ("joint","independent"):
                a=f"neural_{draw}_{tag}_{n}"
                b=f"multiscale_{draw}_{tag}_{n}"
                contrasts[f"{a}_minus_multiscale"]=paired_maps([totals[a]["map_wsr"]],totals[b]["map_wsr"])
    costs={}
    if convergence:
        sel=np.stack(conv_ids)
        for n,parts in conv.items():
            values=np.concatenate(parts)
            costs[n]={label:aggregate(sel[:,0],sel[:,1],values[:,i]) for i,label in enumerate(("true","conditional"))}
        costs["frames"]=len(sel)
    write_json(folder/"ablation.json",dict(seed=seed,frames=len(ids),scores=totals,paired=contrasts,
               screen_convergence=costs,seconds=perf_counter()-start,
               design="Fixed candidate beams. Remove network correction with zero last layer and refit training residuals; break dependence by independent per-link permutations of the same residual samples."))
    print(seed,{k:v["mean_wsr_bit_s_hz"] for k,v in totals.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--convergence",action="store_true")
    a=p.parse_args()
    run(a.seed,a.convergence)
