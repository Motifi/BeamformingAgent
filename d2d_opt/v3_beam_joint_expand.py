"""Expand all strong JointDirections proposals to audit the ceiling of the matched model."""
import argparse
import math
import os
from time import perf_counter
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .v3_direction_api import JointDirections
from .v3_beam_joint_bank import source
from .v3_beam_joint_solver import JointForty
from .v3_beam_joint_model import PosteriorStep
from .v3_beam_joint_calibrated import CalibratedStep
from .v3_beam_joint_train import INPUTS,OUT,apply,data,prior_rates


@torch.no_grad()
def anchors():
    path=OUT/"joint40/seed-0/dev/exact40.npz"
    if path.exists():return path
    history,ids,wt,noise=source(0,"dev");model=JointDirections(0);torch.set_num_threads(1)
    solve=JointForty();rows=[];values=[]
    for i in range(0,len(ids),10):
        sl=slice(i,i+10)
        m,e=model.posterior(history[sl],noise_w=noise[sl],normalized=True)
        gain=np.sqrt(TX_POWER/noise[sl])
        t=[torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in
           (m*gain[:,None,None,None],e*gain[:,None,None,None,None],wt[sl].astype(float))]
        _,w,score=solve(*t);rows.append(w.cpu().numpy());values.append(score.cpu().numpy())
    save_npz(path,ids=ids,unit=np.concatenate(rows),conditional=np.concatenate(values))
    return path


@torch.no_grad()
def run(seed,name):
    f=OUT/name/f"seed-{seed}";dev,ids=data(seed,"dev",1)
    model=(CalibratedStep() if "calibrated" in name else PosteriorStep()).cuda().eval()
    model.load_state_dict(torch.load(f/"head.pt",weights_only=True,map_location="cpu"))
    with np.load(anchors()) as z:
        np.testing.assert_array_equal(ids,z["ids"]);old=z["unit"];scores=z["conditional"]
    rt=load_routes("dev")
    h=np.concatenate([r.h[r.frames].astype(complex)*math.sqrt(TX_POWER/r.noise_w) for r in rt])
    wtrue=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in rt])
    rows=[];preds=[];selected=[];oracles=[];key=[]
    for i in range(len(ids)):
        d={k:dev[k][i:i+1].expand(40,*dev[k].shape[1:]) for k in (*INPUTS,"innov")}
        d["anchor"]=torch.tensor(old[i],device="cuda",dtype=torch.complex64)
        bones,estimate,_,_=apply(model,d,slice(None))
        cp=prior_rates(d,slice(None),bones);cp=cp-cp[:,:1]
        predicted=(.5*(cp+estimate)*d["weight"][:,None]).sum(-1).cpu().numpy()+scores[i,:,None]
        choose=np.unravel_index(predicted.argmax(),predicted.shape)
        v=bones.cpu().numpy().astype(complex);v[:,0]=old[i]
        # Actual H evaluated only after the causal decision.
        power=abs(np.einsum("rtp,ahtp->ahrt",h[i],v))**2
        sig=power.diagonal(axis1=-2,axis2=-1).copy();j=np.arange(8);power[...,j,j]=0
        real=(np.log2(1+sig/(1+power.sum(-1)))*wtrue[i]).sum(-1)
        best=np.unravel_index(real.argmax(),real.shape)
        selected.append(v[choose]*math.sqrt(TX_POWER));oracles.append(v[best]*math.sqrt(TX_POWER))
        rows.append(real);preds.append(predicted);key.append((*choose,*best))
    arr=np.asarray(rows);idx=np.asarray(key);ii=np.arange(len(arr))
    vals=dict(anchor=arr[ii,scores.argmax(-1),0],forty_upper=arr[:,:,0].max(-1),four_hundred_causal=arr[ii,idx[:,0],idx[:,1]],
              four_hundred_upper=arr.max((1,2)),ten_upper_on_chosen_origin=arr[ii,scores.argmax(-1)].max(-1))
    summary={k:aggregate(ids[:,0],ids[:,1],y) for k,y in vals.items()}
    save_npz(f/"expanded400.npz",ids=ids,real_wsr=arr,causal_scores=preds,choice_and_oracle=idx,beam=selected,best=oracles)
    write_json(f/"expanded400.json",summary)
    print(name,seed,{k:round(v["mean_wsr_bit_s_hz"],4) for k,v in summary.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--name",default="matched-calibrated-s1-t1024")
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]);a=p.parse_args()
    for s in a.seeds:run(s,a.name)
