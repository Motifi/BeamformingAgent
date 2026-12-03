"""Measure physical gradient and teacher alignment across identical development anchors."""
import argparse
import math
import torch
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import write_json
from .v3_beam import BeamGenerator
from .v3_beam_field import FieldGenerator
from .v3_beam_teacher import teachers,direction_audit
from .v3_beam_train import OUT,OLD,MODEL,load,matched


def run(seed):
    d,ids=load(seed,"dev")
    ranked,_=matched(OLD/("rank-transfer-"+MODEL)/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz",ids)
    anchor=torch.tensor(ranked/math.sqrt(TX_POWER),dtype=torch.complex64,device="cuda")
    t,valid=teachers(d["truth"],anchor,d["true_weight"])
    out={"analytic_gradient":valid}
    for name in ("t1024-h5","field-t1536-h9","teacher-wsr-t1536","teacher-teacher-t1536"):
        cp=OUT/name/f"seed-{seed}/head.pt"
        if not cp.exists():continue
        net=(BeamGenerator() if name=="t1024-h5" else FieldGenerator()).cuda().eval()
        net.load_state_dict(torch.load(cp,weights_only=True,map_location="cpu"))
        out[name]=direction_audit(net,d,t,anchor)
    write_json(OUT/f"directions-seed-{seed}.json",out)
    print(seed,{k:(round(v["primary_cos_gradient"],4),round(v["primary_cos_wmmse4"],4)) for k,v in out.items() if "primary_cos_gradient" in v},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    a=p.parse_args()
    for seed in a.seeds:run(seed)
