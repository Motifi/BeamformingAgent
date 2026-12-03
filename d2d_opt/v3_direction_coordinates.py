"""Combine individual Tx vectors from 76 causal beams under joint route posteriors."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .rate_rank import Ranker
from .v3_direction import OUT,DirectionNet
from .v3_direction_eval import OLD,POST,conditional_and_rank,joint_library


TX=np.arange(8)


def powers(samples,donor):
    """Return [draw,Rx,Tx,donor] normalized received powers for each stored Tx vector."""
    return abs(np.einsum("srti,kti->srtk",samples,donor,optimize=True))**2


def values(power,items,weight):
    taken=power[:,:,TX[None,:],items].transpose(2,0,1,3)
    signal=taken.diagonal(axis1=2,axis2=3).copy()
    taken[:,:,TX,TX]=0
    return (np.log1p(signal/(1+taken.sum(3)))*weight).sum(2).mean(1)/np.log(2.)


def walk(power,start,weights,sweeps=2):
    indices=start.copy()
    path=[]
    for sweep in range(sweeps):
        for tx in (TX if sweep==0 else TX[::-1]):
            fixed=power[:,:,TX,indices].copy()
            current=fixed.diagonal(axis1=1,axis2=2).copy()
            fixed[:,TX,TX]=0
            fixed[:,:,tx]=0
            den=1.+fixed.sum(-1)
            change=power[:,:,tx,:].transpose(2,0,1).copy()
            signal=np.broadcast_to(current,change.shape).copy()
            signal[:,:,tx]=change[:,:,tx]
            change[:,:,tx]=0
            value=(np.log1p(signal/(den+change))*weights).sum(-1).mean(-1)
            indices[tx]=value.argmax()
            path.append(indices.copy())
    return path


def proposals(p,weights):
    count=p.shape[-1]
    prior=np.broadcast_to(np.arange(count)[:,None],(count,8))
    result=list(prior)
    # Draws with odd library indices are reserved for final independent scoring.
    even=np.arange(0,64,2)
    groups=[even,even[:8],even[8:16]]+[even[i:i+2] for i in range(0,16,2)]
    for subset in groups:
        power=p[subset]
        initial=values(power,prior,weights).argmax()
        for start in (initial,40,41):
            result.extend(walk(power,np.full(8,start),weights))
    return np.stack(result)


def run(seed):
    start=perf_counter()
    torch.set_num_threads(2)
    folder=OUT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    net=DirectionNet(cfg["features"])
    net.load_state_dict(torch.load(folder/"net.pt",weights_only=True,map_location="cpu"))
    net.eval()
    with np.load(OUT/"dev.npz") as z:
        panel={k:z[k] for k in ("f","d","meta","mu","rho","frame","scale","ids")}
    ids=panel["ids"]
    mean,err,_=joint_library(net,panel)
    with np.load(folder/"candidate-beams.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        source=z["beam"]
    with np.load(folder/"dev-candidates.npz") as z:
        orig_score=z["causal_scores"]
        orig_true=z["true_wsr"]
    with np.load(POST) as z:
        cov=z["covariance"]
    rank=Ranker(58)
    rank.load_state_dict(torch.load(OLD/f"rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt",weights_only=True,map_location="cpu"))
    rank.eval()
    assignment=[]
    true_rows=[]
    joint_rows=[]
    scored={}
    out={}
    pos=0
    for r in load_routes("dev"):
        scale=np.sqrt(TX_POWER/r.noise_w)
        x=batch(r,24,r.frames)*scale
        for j,frame in enumerate(r.frames):
            i=pos+j
            donor=source[i]
            p=powers((mean[i,None]+err[i])*scale,donor/np.sqrt(TX_POWER))
            indices=proposals(p,r.weights)
            # Deduplicate equal eight-Tx assignments before more expensive ranking.
            unique,inverse=np.unique(indices,axis=0,return_inverse=True)
            inv=inverse.reshape(-1)
            joint=values(p[1::2],unique,r.weights)
            ref=orig_score[i,:,0]
            np.testing.assert_allclose(joint[inv[:len(donor)]],ref,atol=5e-6,rtol=5e-7)
            shortlist=np.argsort(-joint,kind="stable")[:48]
            old_win=int(orig_score[i,:,3].argmax())
            shortlist=np.unique(np.append(shortlist,inv[old_win]))
            wb=donor[unique[shortlist],TX[None,:]]
            _,ranked=conditional_and_rank(x[j:j+1],mean[i:i+1]*scale,cov[i:i+1]*scale**2,
                                         wb[None],r.weights[None],rank)
            combined=.5*(joint[shortlist]+ranked[0])
            picks={"joint":joint.argmax(),"combined":shortlist[combined.argmax()],"previous":inv[old_win]}
            # All beam assignments and causal decisions are now fixed.
            y=values(powers(r.h[frame:frame+1].astype(complex)/np.sqrt(r.noise_w),donor),unique,r.weights)
            np.testing.assert_allclose(y[inv[:len(donor)]],orig_true[i],atol=6e-6,rtol=5e-7)
            picks["hindsight"]=y.argmax()
            for name,idx in picks.items():
                outgoing=donor[unique[idx],TX]
                scored.setdefault(name,[]).append(y[idx])
                out.setdefault(name,[]).append(outgoing)
            assignment.append(indices.astype(np.uint8))
            true_rows.append(y[inv].astype(np.float32))
            joint_rows.append(joint[inv].astype(np.float32))
        pos+=len(r.frames)
        if pos%156==0:print(seed,pos,flush=True)
    summary={k:aggregate(ids[:,0],ids[:,1],np.array(v)) for k,v in scored.items()}
    method={k:paired_maps([v["map_wsr"]],summary["previous"]["map_wsr"]) for k,v in summary.items()}
    save_npz(folder/"coordinate-beams.npz",ids=ids,donor_indices=np.stack(assignment),true_wsr=np.stack(true_rows),
             joint_score=np.stack(joint_rows),**{k:np.stack(v) for k,v in out.items()})
    write_json(folder/"coordinate.json",dict(seed=seed,count=assignment[0].shape[0],frames=len(ids),scores=summary,
        paired_vs_previous=method,seconds=perf_counter()-start,primary="combined",
        design="11 joint train-route analog subsets, three start policies, two ordered sweeps over all eight Tx. Select on independent odd-index posterior samples; rank 48 highest conditional beams plus the original decision."))
    print(seed,{k:v["mean_wsr_bit_s_hz"] for k,v in summary.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    run(p.parse_args().seed)
