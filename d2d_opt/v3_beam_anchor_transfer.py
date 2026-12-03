"""Development ablation of learned beam updates around newly strengthened causal anchors."""
import argparse
import json
import math
import numpy as np
import torch
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam_field import FieldGenerator
from .v3_beam_train import OUT,INPUTS,load


@torch.no_grad()
def run(seed):
    d,ids=load(seed,"dev")
    index=ROOT/"results/optimization-v3/directions"/f"seed-{seed}"
    anchors={}
    with np.load(index/"strong-control.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        anchors["raw_empirical128_diagnostic"]=z["empirical128"]
    if (index/"hidden-versus-raw.npz").exists():
        with np.load(index/"hidden-versus-raw.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            anchors["hidden_combined"]=z["hidden_combined"]
    routes=load_routes("dev")
    result={}
    out=dict(ids=ids)
    for src in ("field-t1536-h9","teacher-teacher-t1536"):
        cp=OUT/src/f"seed-{seed}/head.pt"
        if not cp.exists():continue
        net=FieldGenerator().cuda().eval()
        net.load_state_dict(torch.load(cp,weights_only=True,map_location="cpu"))
        result[src]={}
        for name,anchor in anchors.items():
            a=torch.tensor(anchor/math.sqrt(TX_POWER),device="cuda",dtype=torch.complex64)
            ww=[];decision=[]
            for i in range(0,len(ids),32):
                sl=slice(i,i+32)
                w,forecast=net(*(d[k][sl] for k in INPUTS[:-1]),a[sl])
                j=(forecast*d["weight"][sl,None]).sum(-1).argmax(-1)
                ww.append(w.cpu().numpy()*math.sqrt(TX_POWER));decision.append(j.cpu().numpy())
            j=np.concatenate(decision);w=np.concatenate(ww).astype(complex);w[:,0]=anchor
            all_scores=[];off=0
            for r in routes:
                local=w[off:off+len(r.frames)];off+=len(r.frames)
                all_scores.append(np.stack([score_physical(r.h[r.frames],local[:,k],r.weights,r.noise_w)[1] for k in range(local.shape[1])],-1))
            true=np.concatenate(all_scores);ii=np.arange(len(ids))
            vals=dict(anchor=true[:,0],primary=true[:,1],causal=true[ii,j],upper=true.max(-1))
            summary={tag:aggregate(ids[:,0],ids[:,1],score) for tag,score in vals.items()}
            summary["paired"]=paired_maps([summary["causal"]["map_wsr"]],summary["anchor"]["map_wsr"])
            result[src][name]=summary
            out[src+"_"+name+"_causal"]=w[ii,j]
            out[src+"_"+name+"_primary"]=w[:,1]
            out[src+"_"+name+"_wsr"]=true
            out[src+"_"+name+"_choice"]=j
            print(seed,src,name,*[round(v["mean_wsr_bit_s_hz"],4) for k,v in summary.items() if k!="paired"],flush=True)
    folder=OUT/"strong-anchor"/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/"frames.npz",**out)
    write_json(folder/"summary.json",dict(arms=result,notes="Raw empirical128 anchor is an equal-information analytic hybrid diagnostic. hidden_combined uses the hidden-only directions branch, when its replay exists. No source arm uses development truth."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    a=p.parse_args()
    for s in a.seeds:run(s)
