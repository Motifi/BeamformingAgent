"""Train fresh complex candidate-generation and selection heads on frozen K24 states."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from torch.nn import functional as F

from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_beamforming.metrics import score_physical
from d2d_history.statistics import paired_maps
from .v3_beam import BeamGenerator,rates
from .v3_beam_cache import OUT


INPUTS=("ctx","rows","mu","cov","weight","anchor")
OLD=ROOT/"results/optimization-v2"
MODEL="hidden-multiscale-implicit-t1024-k24"
CONTROL=OLD/"empirical-risk-k24/dev-scale1-n64-steps64/beams-64.npz"


def load(seed,split):
    folder=OUT/f"cache-{seed}"/split
    info=json.loads((folder/"manifest.json").read_bytes())
    if info["seed"]!=seed or info["split"]!=split or info["history"]!=24:
        raise ValueError("Wrong hidden-state training cache")
    return {k:torch.from_numpy(np.load(folder/(k+".npy"))).cuda() for k in (*INPUTS,"truth","true_weight")},np.load(folder/"ids.npy")


def matched(d,ids):
    with np.load(d,allow_pickle=False) as z:
        np.testing.assert_array_equal(ids,np.stack([z["map_id"],z["route"],z["frame"]],-1))
        return z["beam"], z["wsr"]


@torch.no_grad()
def evaluate(net,data,ids,seed,routes,save=None):
    ranked=OLD/("rank-transfer-"+MODEL)/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz"
    previous,prior_wsr=matched(ranked,ids)
    _,control_wsr=matched(CONTROL,ids)
    external=torch.as_tensor(previous / math.sqrt(TX_POWER),device="cuda",dtype=torch.complex64)
    scor=lambda a:aggregate(ids[:,0],ids[:,1],np.asarray(a))
    report={"control":scor(control_wsr),"old_ranked":scor(prior_wsr)}
    store=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2])
    for name,anchors in (("native",data["anchor"]),("ranked",external)):
        ws=[]; guesses=[]
        for i in range(0,len(ids),32):
            sl=slice(i,i+32)
            w,pred=net(*(data[k][sl] for k in INPUTS[:-1]),anchors[sl])
            ws.append(w.cpu().numpy()*math.sqrt(TX_POWER));guesses.append(pred.cpu().numpy())
        beams=np.concatenate(ws);pred=np.concatenate(guesses)
        # Reference scoring uses the raw double-precision physical channels, after candidates and choices are fixed.
        wt=data["weight"].cpu().numpy()
        choose=(pred*wt[:,None]).sum(-1).argmax(-1)
        scores=[]; start=0
        for route in routes:
            count=len(route.frames)
            x=route.h[route.frames].astype(np.complex128)
            local=beams[start:start+count].astype(np.complex128)
            p=abs(np.einsum("brtp,bhtp->bhrt",x,local))**2
            direct=p.diagonal(axis1=-2,axis2=-1).copy()
            ii=np.arange(8)
            p[...,ii,ii]=0
            scores.append((np.log2(1+direct/(route.noise_w+p.sum(-1)))*route.weights).sum(-1))
            idx=np.arange(count)
            check=score_physical(x,local[idx,choose[start:start+count]],route.weights,route.noise_w)[1]
            np.testing.assert_allclose(check,scores[-1][idx,choose[start:start+count]],rtol=1e-10,atol=1e-10)
            start+=count
        score=np.concatenate(scores); b=np.arange(len(ids))
        causal=score[b,choose]; best=score.max(-1)
        scaled=beams/math.sqrt(TX_POWER)
        overlap=abs((scaled[:,1:]*scaled[:,:1].conj()).sum(-1)).clip(0,1)
        report[name]=dict(anchor=scor(score[:,0]),primary=scor(score[:,1]),selected=scor(causal),upper=scor(best),
                 proposal_means=[scor(x)["mean_wsr_bit_s_hz"] for x in score[:,1:].T],
                 selection_counts=np.bincount(choose,minlength=score.shape[1]).tolist(),
                 mean_chordal_distance=float(np.sqrt(np.maximum(0,1-overlap**2)).mean()),
                 max_power_error_w=float(abs((abs(beams)**2).sum(-1)-TX_POWER).max()),
                 paired_control=paired_maps([scor(causal)["map_wsr"]],report["control"]["map_wsr"]),
                 paired_anchor=paired_maps([scor(causal)["map_wsr"]],scor(score[:,0])["map_wsr"]))
        if save:
            store.update({name+"_candidates":beams,name+"_scores":score,name+"_choices":choose,
                          name+"_predicted_per_user_gain":pred,name+"_beam":beams[b,choose],
                          name+"_wsr":causal,name+"_upper":best})
    if save: save_npz(save,**store)
    return report


def run(seed,args):
    torch.manual_seed(seed)
    folder=OUT/(args.name or f"t{args.steps}-h{args.heads}")/f"seed-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    train,train_ids=load(seed,"train")
    dev,dev_ids=load(seed,"dev")
    routes=load_routes("dev")
    net=BeamGenerator(args.heads).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=args.lr)
    rng=np.random.default_rng(seed)
    visits=np.concatenate([rng.permutation(len(train_ids)) for _ in range(math.ceil(args.steps*args.batch/len(train_ids)))])[:args.steps*args.batch]
    np.save(folder/"train-indices.npy",visits)
    write_json(folder/"config.json",dict(seed=seed,steps=args.steps,batch=args.batch,heads=args.heads,lr=args.lr,
                  base=MODEL,score="mean physical WSR per route, within map and equal maps",
                  source_sha256={f:file_digest(Path(__file__).with_name(f)) for f in ("v3_beam.py","v3_beam_cache.py","v3_beam_train.py")},
                  base_checkpoint_sha256=json.loads((OUT/f"cache-{seed}/train/manifest.json").read_bytes())["base_checkpoint_sha256"],
                  parameters=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name(),
                  objective="45% primary, 40% best and 15% mean true proposal WSR; learned per-user score change with Huber loss",
                  train_indices_sha256=file_digest(folder/"train-indices.npy")))
    mark0=perf_counter()
    initial=evaluate(net,dev,dev_ids,seed,routes,folder/"untrained.npz")
    write_json(folder/"untrained.json",initial)
    print("init",seed,initial["ranked"]["selected"]["mean_wsr_bit_s_hz"],initial["ranked"]["upper"]["mean_wsr_bit_s_hz"],flush=True)
    curve=[]; log=[]; best=None; at=perf_counter(); eval_time=0.
    for step in range(1,args.steps+1):
        i=torch.as_tensor(visits[(step-1)*args.batch:step*args.batch],device="cuda")
        beams,pred=net(*(train[k][i] for k in INPUTS))
        r=rates(train["truth"][i],beams)
        real=(r*train["true_weight"][i,None]).sum(-1)
        g=real[:,1:]-real[:,:1]
        objective=.45*g[:,0].mean()+.4*g.max(-1).values.mean()+.15*g.mean()
        pred_loss=F.smooth_l1_loss(pred[:,1:],(r[:,1:]-r[:,:1]).detach(),beta=.2)
        loss=-objective+2*pred_loss
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        if step==1:
            for name,layer in (("link",net.link_drive[-1]),("free",net.port_drive[-1]),("context",net.context[1]),("rank",net.rank[-1])):
                gn=float(layer.weight.grad.norm())
                if not np.isfinite(gn) or gn==0: raise RuntimeError(f"Broken {name} gradient {gn}")
        optim.step()
        log.append([float(objective.detach()),float(pred_loss.detach()),float(grad)])
        if step%64==0 or step==args.steps:
            v=np.asarray(log);log=[]
            curve.append(dict(step=step,unique_train_frames=len(np.unique(visits[:step*args.batch])),
                        train_seconds=perf_counter()-at-eval_time,train_objective_gain=float(v[:,0].mean()),
                        rank_loss=float(v[:,1].mean()),mean_grad_norm=float(v[:,2].mean()),max_grad_norm=float(v[:,2].max())))
            if step in (128,384,768,args.steps):
                tic=perf_counter()
                score=evaluate(net,dev,dev_ids,seed,routes)
                eval_time+=perf_counter()-tic
                record={k:{n:score[k][n]["mean_wsr_bit_s_hz"] for n in ("anchor","primary","selected","upper")} for k in ("ranked","native")}
                curve[-1]["dev"]=record
                print("dev",seed,step,record,flush=True)
            write_json(folder/"learning.json",curve)
    torch.save(net.state_dict(),folder/"head.pt")
    score=evaluate(net,dev,dev_ids,seed,routes,folder/"frames.npz")
    score.update(train_seconds=curve[-1]["train_seconds"],total_seconds=perf_counter()-mark0,
                train_draws=len(visits),unique_training_frames=len(np.unique(visits)),checkpoint_sha256=file_digest(folder/"head.pt"))
    write_json(folder/"summary.json",score)
    print("trained",seed,score["ranked"]["paired_control"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--steps",type=int,default=1024)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--heads",type=int,default=5)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--name")
    a=p.parse_args()
    for seed in a.seeds: run(seed,a)
