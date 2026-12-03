"""Score the calibrated interference projection on the fixed strong causal anchor."""
import argparse
import json
import math
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from .v3_beam import phase
from .v3_beam_field import FieldGenerator
from .v3_beam_joint_model import PosteriorStep
from .v3_beam_joint_calibrated import CalibratedStep
from .v3_beam_joint_train import apply,data
from .v3_beam_train import OUT


@torch.no_grad()
def run(folder,seed):
    dst=OUT/folder/f"seed-{seed}"
    cfg=json.loads((dst/"config.json").read_bytes())
    d,ids=data(seed,"dev",1,cfg.get("common_direction_posterior_seed",0))
    cls={"field":FieldGenerator,"posterior":PosteriorStep,"calibrated":CalibratedStep}[cfg["architecture"]]
    model=cls().cuda().eval();model.load_state_dict(torch.load(dst/"head.pt",weights_only=True,map_location="cpu"))
    truth=np.concatenate([r.h[r.frames].astype(complex)*math.sqrt(TX_POWER/r.noise_w) for r in load_routes("dev")])
    truth=torch.tensor(truth,device="cuda");pred={"uncalibrated":[],"learned":[]}
    for i in range(0,len(ids),24):
        sl=slice(i,i+24);v=d["anchor"][sl]
        beam,_,st,p=apply(model,d,sl)
        adjusted,mu,_,canonical=st
        h=d["mu"][sl,None]+d["innov"][sl]
        unc=torch.einsum("bsrtp,btp->bsrt",h,v).abs().square().mean(1)
        if p is None:
            nominal=torch.einsum("brtp,btp->brt",mu,canonical)
            corrected=torch.einsum("brtp,btp->brt",adjusted,canonical)
            estimated=(unc+corrected.abs().square()-nominal.abs().square()).clamp_min(0)
        else:estimated=p[:,0]
        pred["uncalibrated"].append(unc);pred["learned"].append(estimated)
    actual=torch.einsum("brtp,btp->brt",truth,d["anchor"].to(truth.dtype)).abs().square()
    eye=torch.eye(8,device="cuda",dtype=torch.bool)
    def physical_metrics(v):
        den=1+v.masked_fill(eye,0).sum(-1)
        power_db=10*torch.log10(den)
        signal=v.diagonal(dim1=-2,dim2=-1)
        return power_db,torch.log2(1+signal/den),10*torch.log10(1+v[:,~eye])
    truth_values=physical_metrics(actual)
    result={}
    for k,vals in pred.items():
        expected=physical_metrics(torch.cat(vals))
        diff=[(x-y).cpu().numpy() for x,y in zip(expected,truth_values)]
        per_frame={"interference_plus_noise_db_mae":abs(diff[0]).mean(-1),"interference_plus_noise_db_bias":diff[0].mean(-1),
                   "plug_in_rx_rate_mae":abs(diff[1]).mean(-1),"individual_cross_power_plus_noise_db_mae":abs(diff[2]).mean(-1)}
        result[k]={name:aggregate(ids[:,0],ids[:,1],v)["mean_wsr_bit_s_hz"] for name,v in per_frame.items()}
    write_json(dst/"leakage.json",dict(fixed_beam="Empirical JointDirections40 winner",seed=seed,scores=result,
               scale="dB errors apply 10*log10 after including normalized receiver noise 1. Plug-in rate is diagnostic."))
    print(folder,seed,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",required=True);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    a=p.parse_args()
    for s in a.seeds:run(a.folder,s)
