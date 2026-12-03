"""Train and test a local beam correction with the same causal JointDirections starting policy."""
import argparse
from pathlib import Path
import json
import math
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import TX_POWER,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam import rates
from .v3_beam_field import FieldGenerator,auxiliary
from .v3_beam_joint_model import PosteriorStep
from .v3_beam_joint_calibrated import CalibratedStep
from .v3_beam_train import INPUTS,OUT


def data(seed,split,stride,posterior_seed=0):
    folder=OUT/"joint40"/f"seed-{posterior_seed}"/split
    base=OUT/f"cache-{seed}"/split
    ids=np.load(base/"ids.npy")
    np.testing.assert_array_equal(ids,np.load(folder/"ids.npy"))
    use=np.ones(len(ids),dtype=bool) if split=="dev" else (ids[:,2]-ids[:,2].min())%stride==0
    if not np.all(np.load(folder/"valid.npy")[use]):raise ValueError(f"Unfinished {seed} {split} causal bank")
    out={}
    for k in (*INPUTS,"innov","truth","true_weight"):
        path=folder if k in ("anchor","mu","cov","innov") else base
        out[k]=torch.from_numpy(np.asarray(np.load(path/(k+".npy"),mmap_mode="r")[use])).cuda()
    return out,ids[use]


def apply(model,data,sel):
    x=[data[k][sel] for k in INPUTS]
    if isinstance(model,PosteriorStep):
        return model(*x,data["innov"][sel])
    w,p,f=model(*x,supervision=True)
    return w,p,f,None


def prior_rates(d,idx,w):
    h=d["mu"][idx,None]+d["innov"][idx]
    f=torch.einsum("bsrtp,bhtp->bhsrt",h,w)
    p=f.abs().square()
    den=1+p.masked_fill(torch.eye(8,dtype=torch.bool,device=w.device),0).sum(-1)
    return torch.log2(1+p.diagonal(dim1=-2,dim2=-1)/den).mean(2)


@torch.no_grad()
def evaluate(net,d,ids,routes,folder=None):
    proposed=[];indices={k:[] for k in ("head","empirical","blend")}
    for i in range(0,len(ids),24):
        sl=slice(i,i+24);w,p,_,_=apply(net,d,sl)
        cond=prior_rates(d,sl,w);cond=cond-cond[:,:1]
        for k,pred in zip(indices,(p,cond,.5*(p+cond))):
            indices[k].append((pred*d["weight"][sl,None]).sum(-1).argmax(-1).cpu().numpy())
        proposed.append(w.cpu().numpy()*math.sqrt(TX_POWER))
    allw=np.concatenate(proposed)
    # Assign physical truth only after every decision has been fixed.
    alltrue=[];first=0
    for rt in routes:
        w=allw[first:first+len(rt.frames)];first+=len(rt.frames)
        alltrue.append(np.stack([score_physical(rt.h[rt.frames],w[:,j],rt.weights,rt.noise_w)[1] for j in range(w.shape[1])],-1))
    true=np.concatenate(alltrue);ar=np.arange(len(ids))
    policies={k:np.concatenate(j) for k,j in indices.items()}
    values={"anchor":true[:,0],"primary":true[:,1],"upper":true.max(-1),**{k:true[ar,j] for k,j in policies.items()}}
    res={k:aggregate(ids[:,0],ids[:,1],y) for k,y in values.items()}
    res["blend_vs_same_anchor"]=paired_maps([res["blend"]["map_wsr"]],res["anchor"]["map_wsr"])
    if folder is not None:
        save_npz(folder,ids=ids,true_wsr=true,beams=allw,**{k+"_choice":j for k,j in policies.items()})
    return res


def run(a,seed):
    shared={}
    if seed!=a.posterior_seed:
        from .v3_beam_joint_bank import source
        for split in ("dev","train"):
            h1,id1,w1,n1=source(seed,split);h0,id0,w0,n0=source(a.posterior_seed,split)
            for label,lhs,rhs in (("history",h1,h0),("ids",id1,id0),("weights",w1,w0),("noise",n1,n0)):
                # Test whole arrays in bounded blocks before reusing any anchor.
                same=all(np.array_equal(lhs[j:j+64],rhs[j:j+64]) for j in range(0,len(id1),64))
                if not same:raise ValueError(f"Different {split} {label}. Rebuild its physical bank.")
            shared[split]=len(id1)
    train,ids=data(seed,"train",a.stride,a.posterior_seed);dev,did=data(seed,"dev",1,a.posterior_seed);r=load_routes("dev")
    torch.manual_seed(seed)
    net={"posterior":PosteriorStep,"field":FieldGenerator,"calibrated":CalibratedStep}[a.model]().cuda().eval()
    name=f"matched-{a.model}-s{a.stride}-t{a.steps}";folder=OUT/name/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    frozen=FieldGenerator().cuda().eval()
    frozen.load_state_dict(torch.load(OUT/"field-t1536-h9"/f"seed-{seed}/head.pt",weights_only=True,map_location="cpu"))
    before=evaluate(net,dev,did,r,folder/"untrained.npz")
    previous=evaluate(frozen,dev,did,r,folder/"transferred.npz")
    write_json(folder/"controls.json",dict(same_head_untrained=before,old_anchor_trained_head_frozen=previous))
    print("controls",seed,before["anchor"]["mean_wsr_bit_s_hz"],before["blend"]["mean_wsr_bit_s_hz"],previous["blend"]["mean_wsr_bit_s_hz"],flush=True)
    rng=np.random.default_rng(seed)
    selections=np.concatenate([rng.permutation(len(ids)) for _ in range(math.ceil(a.steps*a.batch/len(ids)))])[:a.steps*a.batch]
    np.save(folder/"draw_frame_keys.npy",ids[selections])
    config=dict(seed=seed,name=name,architecture=a.model,steps=a.steps,batch=a.batch,stride=a.stride,trainable_parameters=sum(x.numel() for x in net.parameters()),
                common_direction_posterior_seed=a.posterior_seed,bit_identical_observation_frames=shared,
                unique_training=len(np.unique(selections)),draws=len(selections),maps=len(set(ids[:,0])),
                input="Final 230M hidden-state context, numerical rows, weights, same JointDirections mean and empirical uncertainty. Query-map-excluded training innovations.",
                anchor="Odd-sample empirical winner of 40 stand-alone JointDirections beams. Same solver and selection in training and development.",
                primary_selection="Equal blend of per-user predicted improvement and empirical improvement on sixteen causal innovations",
                source_sha256={f:file_digest(Path(__file__).with_name(f)) for f in ("v3_beam_joint_train.py","v3_beam_joint_model.py","v3_beam_joint_calibrated.py","v3_beam_joint_bank.py","v3_beam_joint_solver.py","v3_beam_history.py","v3_beam_field.py","v3_beam.py")})
    write_json(folder/"config.json",config)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007)
    tic=perf_counter();vt=0;curve=[];logs=[]
    for step in range(1,a.steps+1):
        idx=torch.tensor(selections[(step-1)*a.batch:step*a.batch],device="cuda")
        proposals,pred,field,pwr=apply(net,train,idx)
        real=rates(train["truth"][idx],proposals)
        rr=real[:,1:]-real[:,:1]
        gain=(rr*train["true_weight"][idx,None]).sum(-1)
        score=.65*gain[:,0].mean()+.30*gain.max(-1).values.mean()+.05*gain.mean()
        rank=F.smooth_l1_loss(pred[:,1:],rr.detach(),beta=.2)
        spatial=auxiliary(field,train["truth"][idx])
        power_loss=real.new_zeros(())
        if pwr is not None:
            target=torch.einsum("brtp,bhtp->bhrt",train["truth"][idx],proposals.detach()).abs().square()
            power_loss=F.smooth_l1_loss(pwr.log1p(),target.log1p(),beta=.3)
        loss=-score+.3*spatial+2*rank+.6*power_loss
        if a.model=="calibrated":
            prior=prior_rates(train,idx,proposals)
            per_head=((prior[:,1:]-prior[:,:1])*train["weight"][idx,None]).sum(-1)
            # Shrink the realized high-variance gain estimate toward the causal empirical estimate.
            loss=loss-.6*(.7*per_head[:,0].mean()+.3*per_head.mean())
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True);opt.step()
        logs.append([float(score.detach()),float(rank.detach()),float(power_loss.detach()),float(gn)])
        if step%64==0 or step==a.steps:
            row=dict(step=step,unique_frames=len(np.unique(selections[:step*a.batch])),train_sec=perf_counter()-tic-vt,
                     mean_policy_rank_power_grad=np.mean(logs,0).tolist(),max_gradient=float(np.max(logs,0)[-1]));logs=[]
            if step in (256,768,a.steps):
                now=perf_counter()
                res=evaluate(net,dev,did,r,folder/("frames.npz" if step==a.steps else f"frames-{step}.npz"))
                if step!=a.steps:torch.save(net.state_dict(),folder/f"head-{step}.pt")
                vt+=perf_counter()-now
                row["dev"]={k:res[k]["mean_wsr_bit_s_hz"] for k in ("anchor","primary","head","empirical","blend","upper")}
                print(name,seed,step,row["dev"],flush=True)
            curve.append(row);write_json(folder/"curve.json",curve)
    torch.save(net.state_dict(),folder/"head.pt")
    res.update(checkpoint_sha256=file_digest(folder/"head.pt"),config=config,train_seconds=curve[-1]["train_sec"])
    write_json(folder/"summary.json",res)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",choices=("field","posterior","calibrated"),required=True)
    p.add_argument("--posterior-seed",type=int,default=0)
    p.add_argument("--seeds",nargs="+",type=int,default=[0]);p.add_argument("--steps",type=int,default=1024);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--stride",type=int,default=4);a=p.parse_args()
    for seed in a.seeds:run(a,seed)
