"""End-to-end K24 development policy, from raw causal CSI to a new joint beam."""
import argparse
import math
import numpy as np
import torch
from d2d_beamforming.simulation import ROOT,TX_POWER
from d2d_history.baseline import batch,write_json
from d2d_history.data import load_routes,history
from .confirmation_engine import Method
from .v3_beam_field import FieldGenerator
from .v3_beam_train import OUT
import json


class V3Policy:
    def __init__(self,seed):
        spec=json.loads((ROOT/"results/optimization-v2/confirmation/lock.json").read_bytes())["spec"]
        self.old=Method(spec["method"],seed)
        self.net=FieldGenerator(9).cuda().eval()
        self.net.load_state_dict(torch.load(OUT/"field-t1536-h9"/f"seed-{seed}/head.pt",weights_only=True,map_location="cpu"))

    @torch.no_grad()
    def __call__(self,window,weights,noise):
        if window.ndim!=5 or window.shape[1:]!=(24,8,8,4) or not np.iscomplexobj(window):
            raise ValueError("Expect chronological complex [B,K=24,R=8,T=8,P=4]")
        old=self.old
        x=torch.tensor(window.astype(np.complex64),device="cuda")
        wt=torch.tensor(weights.astype(np.float32),device="cuda")
        n=torch.full((len(window),),noise,dtype=torch.float32,device="cuda")
        z=old.model.encode(x,wt,n)
        context=z[:,1::2].reshape(len(x),8,8,-1)
        f=old.mod.decode(z,old.model.head.final_norm,old.model.head.features)
        rows=torch.view_as_complex(f[...,:-4].reshape(len(x),8,8,-1,4,2).contiguous())
        gain=torch.expm1(8*f[...,-4:-3])
        rows=rows*gain.unsqueeze(-2)
        mu,cov,weight=old.model.head.posterior(z)
        decoded=(rows[...,:24,:].permute(0,3,1,2,4).cpu().numpy(),mu.cpu().numpy().astype(complex),
                 cov.cpu().numpy().astype(complex),weight.cpu().numpy().astype(float))
        anchor=old.rank(decoded)
        v=torch.tensor(anchor/math.sqrt(TX_POWER),device="cuda",dtype=torch.complex64)
        ws,estimate=self.net(context.half(),rows[...,20:,:],mu,cov,weight,v)
        choice=(estimate*weight[:,None]).sum(-1).argmax(-1)
        selected=ws[torch.arange(len(x),device="cuda"),choice]*math.sqrt(TX_POWER)
        return selected.cpu().numpy()


def audit(seed):
    rt=load_routes("dev")
    policy=V3Policy(seed)
    with np.load(OUT/"field-t1536-h9"/f"seed-{seed}/frames.npz") as z:
        ids=np.stack([z["map_id"],z["route"],z["frame"]],-1)
        ref=z["ranked_beam"]
    rows=[]
    for i,r in enumerate((rt[0],rt[len(rt)//2],rt[-1])):
        f=int(r.frames[len(r.frames)//2])
        obs=batch(r,24,[f]); ww=np.array(r.weights)[None]
        chosen=policy(obs,ww,r.noise_w)[0]
        edited=r.h.copy();edited[f:]=-11j*edited[f:]
        after=policy(history(edited,f,24)[None],ww,r.noise_w)[0]
        np.testing.assert_array_equal(after,chosen)
        key=np.nonzero((ids==[r.map_id,r.route_id,f]).all(-1))[0][0]
        project=lambda w:w[..., :,None]*w[...,None,:].conj()/TX_POWER
        p=abs(project(chosen)-project(ref[key])).max()
        from d2d_beamforming.metrics import score_physical
        measured=score_physical(r.h[f:f+1],chosen[None],r.weights,r.noise_w)[1][0]
        cached=score_physical(r.h[f:f+1],ref[key:key+1],r.weights,r.noise_w)[1][0]
        rows.append(dict(map_id=int(r.map_id),route=int(r.route_id),frame=f,raw_wsr=float(measured),cached_wsr=float(cached),
                         wsr_abs_difference=float(abs(measured-cached)),projector_max_delta=float(p),
                         future_permutation_beam_exact=bool(np.array_equal(chosen,after)),
                         max_abs_tx_power_error_w=float(abs((abs(chosen)**2).sum(-1)-TX_POWER).max())))
    write_json(OUT/"field-t1536-h9"/f"seed-{seed}/raw-replay.json",rows)
    print(seed,rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    a=p.parse_args();torch.set_num_threads(1)
    for seed in a.seeds:audit(seed)
