"""Apply a trained beam generator to every old causal proposal, then score the expanded set."""
import argparse
import json
import math
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam import BeamGenerator
from .v3_beam_field import FieldGenerator
from .v3_beam_train import INPUTS,OUT,CONTROL,load,matched


@torch.no_grad()
def run(seed,name):
    folder=OUT/name/f"seed-{seed}"
    dev,ids=load(seed,"dev")
    cfg=json.loads((folder/"config.json").read_bytes())
    field_policy=name.startswith(("field-","teacher-"))
    klass=FieldGenerator if field_policy else BeamGenerator
    heads=cfg.get("heads",9 if field_policy else 5)
    net=klass(heads).cuda().eval()
    net.load_state_dict(torch.load(folder/"head.pt",weights_only=True,map_location="cpu"))
    with np.load(OUT/"old84"/f"seed-{seed}"/"frames.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        previous=z["beam"];old_pred=z["causal_predicted_wsr"];old_score=z["real_wsr"]
    _,ctrl=matched(CONTROL,ids)
    rt=load_routes("dev")
    raw=np.concatenate([r.h[r.frames] for r in rt]).astype(np.complex128)
    wt=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in rt])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in rt])
    groups=(1,4,12,84); order=np.argsort(-old_pred,axis=-1)
    pred=[]; scores=[];chosen={n:[] for n in groups}; best={n:[] for n in groups}
    start=perf_counter()
    for i in range(len(ids)):
        ranks=order[i]
        v=previous[i,ranks]
        # Inference consumes only an old beam and frozen hidden readouts for the same frame.
        anchor=torch.as_tensor(v/math.sqrt(TX_POWER),dtype=torch.complex64,device="cuda")
        inputs=[dev[k][i:i+1].expand(len(v),*dev[k].shape[1:]) for k in INPUTS[:-1]]
        w,delta=net(*inputs,anchor)
        forecast=(delta*inputs[-1][:,None]).sum(-1).cpu().numpy()+old_pred[i,ranks,None]
        proposals=w.cpu().numpy()*math.sqrt(TX_POWER)
        proposals[:,0]=v
        selects={n:np.unravel_index(np.argmax(forecast[:n]),forecast[:n].shape) for n in groups}
        # True CSI enters only after all causal indices are frozen.
        p=abs(np.einsum("rtp,ahtp->ahrt",raw[i],proposals.astype(np.complex128),optimize=True))**2
        sig=p.diagonal(axis1=-2,axis2=-1).copy();j=np.arange(8);p[...,j,j]=0
        score=(np.log2(1+sig/(noise[i]+p.sum(-1)))*wt[i]).sum(-1)
        np.testing.assert_allclose(score[:,0],old_score[i,ranks],rtol=5e-6,atol=3e-5)
        score[:,0]=old_score[i,ranks]
        for n,key in selects.items():
            oracle=np.unravel_index(score[:n].argmax(),score[:n].shape)
            chosen[n].append((proposals[key],score[key],forecast[key],*key))
            best[n].append((proposals[oracle],score[oracle],*oracle))
        pred.append(forecast);scores.append(score)
    agg=lambda x:aggregate(ids[:,0],ids[:,1],np.asarray(x,dtype=float))
    a=agg(old_score[np.arange(len(ids)),order[:,0]]);b=agg(old_score.max(-1))
    res=dict(seed=seed,source=name,old_selected=a,old_upper=b,control=agg(ctrl),seconds=perf_counter()-start,
             true_scoring="Truth is used after selection only. Old anchors are sorted by the frozen old causal ranker.",
             checkpoint_sha256=file_digest(folder/"head.pt"),expansions={})
    data=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],anchor_indices=order,
              forecast_wsr=np.asarray(pred),true_wsr=np.asarray(scores))
    for n in groups:
        ch,qs,_,ki,kj=zip(*chosen[n]);oh,os,oi,oj=zip(*best[n])
        causal=agg(qs);upper=agg(os)
        res["expansions"][str(n)]=dict(causal=causal,upper=upper,old_anchor_count=n,beam_count=n*(heads+1),
                    causal_vs_old=paired_maps([causal["map_wsr"]],a["map_wsr"]),
                    causal_vs_control=paired_maps([causal["map_wsr"]],res["control"]["map_wsr"]),
                    upper_vs_old84=paired_maps([upper["map_wsr"]],b["map_wsr"]),
                    fraction_generated_winners=float(np.mean(np.array(kj)>0)))
        data.update({f"selected_{n}":ch,f"oracle_{n}":oh,f"choice_{n}":np.stack([ki,kj],-1),
                     f"oracle_choice_{n}":np.stack([oi,oj],-1),f"wsr_{n}":qs,f"upper_{n}":os})
    dest=folder/"expansion";dest.mkdir(exist_ok=True)
    save_npz(dest/"frames.npz",**data);write_json(dest/"summary.json",res)
    print(name,seed,{k:[v["causal"]["mean_wsr_bit_s_hz"],v["upper"]["mean_wsr_bit_s_hz"]] for k,v in res["expansions"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--name",required=True);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    a=p.parse_args()
    for seed in a.seeds: run(seed,a.name)
