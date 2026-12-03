"""Postdecision development intervention isolating beam-direction and step-size error."""
import argparse
import math
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .v3_beam import norm,rates
from .v3_beam_teacher import displacement,teachers
from .v3_beam_cache import OUT


@torch.no_grad()
def run(seed):
    root=OUT/"teacher-teacher-t1536"/f"seed-{seed}"
    with np.load(root/"frames.npz") as z:
        ids=np.stack((z["map_id"],z["route"],z["frame"]),-1)
        fixed=z["ranked_candidates"][:,:2].astype(complex)/math.sqrt(TX_POWER)
    ref,pred=torch.as_tensor(fixed,device="cuda").unbind(1)
    ref=ref/norm(ref);pred=pred/norm(pred)
    rt=load_routes("dev")
    actual=np.concatenate([r.h[r.frames].astype(np.complex128)*np.sqrt(TX_POWER/r.noise_w) for r in rt])
    weights=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in rt])
    expected=[(r.map_id,r.route_id,int(f)) for r in rt for f in r.frames];np.testing.assert_array_equal(ids,expected)
    h=torch.tensor(actual,device="cuda");wt=torch.tensor(weights,device="cuda",dtype=torch.float64)
    (grad,step1,step4,oracle),valid=teachers(h,ref,wt)
    target=step4.to(h.dtype);pd=displacement(ref,pred)
    def orient(d):return d/norm(d).clamp_min(1e-15)
    def angle(d):return norm(d).clamp(0,1).asin()
    def rotate(direction,size):
        w=ref*torch.cos(size)+orient(direction)*torch.sin(size)
        return w/norm(w).clamp_min(1e-15)
    scaled=[0.,.25,.5,1.,2.,4.]
    candidates=[rotate(pd,alpha*angle(pd)) for alpha in scaled]
    candidates.extend((rotate(target,angle(pd)),rotate(pd,angle(target)),rotate(target,angle(target)),rotate(grad.to(h.dtype),angle(pd))))
    values=(rates(h,torch.stack(candidates,1))*wt[:,None]).sum(-1).cpu().numpy()
    vals=dict(anchor=values[:,0],true_wsr_at_learned_direction_and_magnitude=values[:,3],
              best_true_global_step_on_learned_direction=values[:,:len(scaled)].max(-1),
              true_four_step_direction_with_learned_tx_magnitudes=values[:,6],
              learned_direction_with_true_four_step_tx_magnitudes=values[:,7],true_four_step=values[:,8],
              true_gradient_with_learned_tx_magnitudes=values[:,9])
    # An infeasible choice of magnitude on the realized channel provides a diagnostic upper bound only.
    stats={name:aggregate(ids[:,0],ids[:,1],a) for name,a in vals.items()}
    save_npz(root/"step-diagnostic.npz",ids=ids,wsrs=values,scales=scaled)
    report=dict(seed=seed,scope="Postdecision only after fixed causal beams",metrics=stats,
                finite_difference=valid,selected_global_scale_counts=np.bincount(values[:,:6].argmax(-1),minlength=6).tolist())
    write_json(root/"step-diagnostic.json",report)
    print(seed,{k:round(x["mean_wsr_bit_s_hz"],4) for k,x in stats.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);a=p.parse_args()
    for s in a.seeds:run(s)
