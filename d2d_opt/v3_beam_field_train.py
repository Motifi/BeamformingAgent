"""Train the joint field-driven beam update with realized WSR and spatial supervision."""
import argparse
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from .v3_beam import rates
from .v3_beam_field import FieldGenerator,auxiliary
from .v3_beam_train import INPUTS,OUT,evaluate,load


def run(a,seed):
    folder=OUT/f"field-t{a.steps}-h{a.heads}"/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    tr,ids=load(seed,"train");dev,did=load(seed,"dev");routes=load_routes("dev")
    torch.manual_seed(seed)
    net=FieldGenerator(a.heads).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    order=np.concatenate([rng.permutation(len(ids)) for _ in range(math.ceil(a.steps*a.batch/len(ids)))])[:a.steps*a.batch]
    np.save(folder/"train-indices.npy",order)
    write_json(folder/"config.json",dict(seed=seed,steps=a.steps,batch=a.batch,heads=a.heads,lr=.001,
               train_indices_sha256=file_digest(folder/"train-indices.npy"),unique_training_frames=len(set(order)),
               source_sha256={name:file_digest(Path(__file__).with_name(name)) for name in ("v3_beam_field.py",
               "v3_beam_field_train.py","v3_beam_train.py","v3_beam.py","v3_beam_cache.py")},
               objective="Realized WSR and gauge-aligned four-port field error. One neutral and eight receiver-deemphasized joint directions."))
    base=evaluate(net,dev,did,seed,routes,folder/"untrained.npz")
    write_json(folder/"untrained.json",base)
    print("untrained",seed,base["ranked"]["selected"]["mean_wsr_bit_s_hz"],base["ranked"]["upper"]["mean_wsr_bit_s_hz"],flush=True)
    logs=[];curve=[]; tic=perf_counter();eval_sec=0.
    for i in range(a.steps):
        sel=torch.tensor(order[i*a.batch:(i+1)*a.batch],device="cuda")
        beams,estimate,state=net(*(tr[k][sel] for k in INPUTS),supervision=True)
        actual=rates(tr["truth"][sel],beams)
        true_delta=actual[:,1:]-actual[:,:1]
        gain=(true_delta*tr["true_weight"][sel,None]).sum(-1)
        policy=.35*gain[:,0].mean()+.6*gain.max(-1).values.mean()+.05*gain.mean()
        spatial=auxiliary(state,tr["truth"][sel])
        rank=F.smooth_l1_loss(estimate[:,1:],true_delta.detach(),beta=.25)
        loss=-policy+.5*spatial+2*rank
        optimizer.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        if i==0:
            stats={name:float(obj.weight.grad.norm()) for name,obj in (("field",net.field[-1]),("schedule",net.schedule[-1]),("rank",net.rank[-1]))}
            stats["step_scale"]=float(net.steps.grad.norm())
            if min(stats.values())<=0:raise RuntimeError(stats)
            write_json(folder/"gradients.json",stats)
        optimizer.step()
        logs.append([float(policy.detach()),float(spatial.detach()),float(rank.detach()),float(gn)])
        step=i+1
        if step%64==0 or step==a.steps:
            row=dict(step=step,train_seconds=perf_counter()-tic-eval_sec,
                     mean_policy_aux_rank_gradient=np.mean(logs,0).tolist(),max_gradient=float(np.max(logs,0)[-1]))
            logs=[]
            if step in (128,512,1024,a.steps):
                now=perf_counter()
                out=evaluate(net,dev,did,seed,routes)
                eval_sec+=perf_counter()-now
                row["dev"]={k:{v:out[k][v]["mean_wsr_bit_s_hz"] for v in ("anchor","primary","selected","upper")} for k in ("native","ranked")}
                print(seed,step,row["dev"],flush=True)
            curve.append(row);write_json(folder/"learning.json",curve)
    torch.save(net.state_dict(),folder/"head.pt")
    out=evaluate(net,dev,did,seed,routes,folder/"frames.npz")
    out.update(train_seconds=curve[-1]["train_seconds"],unique_training_frames=len(set(order)),draws=len(order),checkpoint_sha256=file_digest(folder/"head.pt"))
    write_json(folder/"summary.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--steps",type=int,default=1536);p.add_argument("--heads",type=int,default=9);p.add_argument("--batch",type=int,default=32)
    args=p.parse_args()
    for seed in args.seeds:run(args,seed)
