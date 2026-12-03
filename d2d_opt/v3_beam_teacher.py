"""Training-only projected physical WSR gradients and monotone sphere-WMMSE teachers."""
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
from .learned import refine
from .v3_beam import norm,phase,rates
from .v3_beam_field import FieldGenerator,auxiliary
from .v3_beam_train import INPUTS,OUT,evaluate,load


def tangent(v,u):
    return u-v*(v.conj()*u).sum(-1,keepdim=True)


def displacement(v,u):
    a=(u.conj()*v).sum(-1,keepdim=True)
    return tangent(v,u*phase(a))


def real_gradient(h,v,weight):
    field=torch.einsum("brtp,btp->brt",h,v)
    power=field.abs().square()
    j=torch.arange(8,device=h.device)
    sig=power[:,j,j]
    d=1+power.masked_fill(torch.eye(8,device=h.device,dtype=torch.bool),0).sum(-1)
    price=weight*sig/(d*(sig+d))
    drive=(weight*field[:,j,j]/d)[...,None]*h[:,j,j].conj()
    grad=drive-torch.einsum("br,brt,brti->bti",price.to(h.dtype),field,h.conj())
    return (2/math.log(2))*tangent(v,grad)


@torch.no_grad()
def teachers(truth,anchor,weight):
    def join(values):return torch.cat(values)
    samples=[];diagnostic={}
    for i in range(0,len(anchor),64):
        sl=slice(i,i+64)
        h=truth[sl].to(torch.complex128);w=anchor[sl].to(h.dtype);w=w/norm(w)
        wt=weight[sl].double()
        q=h.conj().unsqueeze(-1)*h.unsqueeze(-2)
        grad=real_gradient(h,w,wt)
        one,_=refine(q,h,wt,w[:,None],1,True)
        four,_=refine(q,h,wt,one,3,True)
        beams=torch.stack((w,one[:,0],four[:,0]),1)
        rewards=(rates(h,beams)*wt[:,None]).sum(-1)
        if float((rewards[:,1:]-rewards[:,:-1]).min())<-.0001:
            raise ValueError("The true-CSI WMMSE teacher decreased the true WSR")
        t1=displacement(w,one[:,0]);t4=displacement(w,four[:,0])
        samples.append([a.to(torch.complex64) for a in (grad,t1,t4)]+[rewards.float()])
        if i==0:
            rng=torch.Generator(device=w.device).manual_seed(7710)
            u=tangent(w,torch.randn(w.shape,dtype=w.dtype,device=w.device,generator=rng))
            u=u/norm(u)
            eps=1e-6
            lo=w-eps*u;hi=w+eps*u
            s=(rates(h,torch.stack([lo/norm(lo),hi/norm(hi)],1))*wt[:,None]).sum(-1)
            fd=(s[:,1]-s[:,0])/(2*eps)
            analytic=(grad.conj()*u).real.sum((-1,-2))
            diagnostic=dict(max_gradient_directional_error=float((fd-analytic).abs().max()),
                            max_gradient_relative_error=float(((fd-analytic).abs()/(1+analytic.abs())).max()),
                            gradient_orthogonality=float((w.conj()*grad).sum(-1).abs().max()))
    return tuple(join(values) for values in zip(*samples)),diagnostic


def cosine(a,b):
    return (a.conj()*b).real.sum(-1)/(norm(a).squeeze(-1).clamp_min(1e-6)*norm(b).squeeze(-1).clamp_min(1e-6))


def supervised(beams,anchor,teacher):
    grad,one,four=teacher
    v=anchor/norm(anchor)
    d=displacement(v[:,None],beams[:,1:])
    primary=d[:,0]
    sc=norm(four).clamp_min(.022)
    match=F.smooth_l1_loss(torch.view_as_real(primary/sc),torch.view_as_real(four/sc),beta=.35)
    # A smooth floor avoids singular gradients when the initial correction is zero.
    def soft_cos(a,b):
        return (a.conj()*b).real.sum(-1)/(norm(a).squeeze(-1).clamp_min(.012)*norm(b).squeeze(-1).clamp_min(.001))
    align4=soft_cos(primary,four)
    align_g=soft_cos(primary,grad)
    best=soft_cos(d,one[:,None]).mean(-1).amax(-1)
    return match-.5*align4.mean()-.15*align_g.mean()-.2*best.mean()


@torch.no_grad()
def direction_audit(net,data,teacher,anchor):
    metrics=[]
    g,t1,t4,reward=teacher
    for i in range(0,len(anchor),32):
        sl=slice(i,i+32)
        beams,est=net(*(data[k][sl] for k in INPUTS[:-1]),anchor[sl])
        j=(est*data["weight"][sl,None]).sum(-1).argmax(-1)
        ix=torch.arange(len(j),device=j.device)
        v=anchor[sl]/norm(anchor[sl])
        d=displacement(v,beams[:,1]);selected=displacement(v,beams[ix,j])
        metrics.append(torch.stack([cosine(d,g[sl]).mean(-1),cosine(d,t1[sl]).mean(-1),cosine(d,t4[sl]).mean(-1),
             cosine(selected,g[sl]).mean(-1),cosine(selected,t4[sl]).mean(-1),
             norm(d).mean((-1,-2)),norm(t4[sl]).mean((-1,-2)),(reward[sl,1]-reward[sl,0]),(reward[sl,2]-reward[sl,0])],-1))
    values=torch.cat(metrics).mean(0).tolist()
    return dict(zip(("primary_cos_gradient","primary_cos_wmmse1","primary_cos_wmmse4","chosen_cos_gradient",
                     "chosen_cos_wmmse4","primary_tangent_norm","teacher4_tangent_norm","hindsight_one_gain",
                     "hindsight_four_gain"),values))


def run(a,seed):
    folder=OUT/f"teacher-{a.loss}-t{a.steps}"/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    tr,ids=load(seed,"train");dev,did=load(seed,"dev");routes=load_routes("dev")
    torch.manual_seed(seed)
    net=FieldGenerator(9).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    ts=perf_counter()
    labels,grad_train=teachers(tr["truth"],tr["anchor"],tr["true_weight"])
    train_teacher_sec=perf_counter()-ts
    from .v3_beam_train import OLD,MODEL,matched
    ranked,_=matched(OLD/("rank-transfer-"+MODEL)/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz",did)
    from d2d_beamforming.simulation import TX_POWER
    anch=torch.tensor(ranked/np.sqrt(TX_POWER),dtype=torch.complex64,device="cuda")
    dev_labels,grad_dev=teachers(dev["truth"],anch,dev["true_weight"])
    rng=np.random.default_rng(seed)
    order=np.concatenate([rng.permutation(len(ids)) for _ in range(math.ceil(a.steps*a.batch/len(ids)))])[:a.steps*a.batch]
    np.save(folder/"train-indices.npy",order)
    coeff={"wsr":(0.,0.),"field":(.5,0.),"teacher":(.5,.45),"teacheronly":(0.,.45)}[a.loss]
    write_json(folder/"config.json",dict(loss=a.loss,source_sha256={f:file_digest(Path(__file__).with_name(f)) for f in
               ("v3_beam.py","v3_beam_field.py","v3_beam_teacher.py","v3_beam_train.py","v3_beam_cache.py")},
               seed=seed,steps=a.steps,batch=a.batch,train_indices_sha256=file_digest(folder/"train-indices.npy"),
               coefficients_field_and_teacher=coeff,development_is_diagnostic_only=True,
               train_teacher_seconds=train_teacher_sec,
               teacher="Known training H only: analytic true infinitesimal tangent gradient, monotone single-step and four-step unit-sphere WMMSE. Per-transmitter alignment removes complex gauge."))
    write_json(folder/"gradient-audit.json",dict(train=grad_train,dev=grad_dev))
    tic=perf_counter();val_secs=0.;curve=[];logs=[]
    for s in range(1,a.steps+1):
        sel=torch.as_tensor(order[(s-1)*a.batch:s*a.batch],device="cuda")
        beams,forecast,state=net(*(tr[k][sel] for k in INPUTS),supervision=True)
        actual=rates(tr["truth"][sel],beams)
        gain_per_rx=actual[:,1:]-actual[:,:1]
        gain=(gain_per_rx*tr["true_weight"][sel,None]).sum(-1)
        policy=.35*gain[:,0].mean()+.6*gain.max(-1).values.mean()+.05*gain.mean()
        field=auxiliary(state,tr["truth"][sel])
        teacher=supervised(beams,tr["anchor"][sel],tuple(y[sel] for y in labels[:3]))
        rank=F.smooth_l1_loss(forecast[:,1:],gain_per_rx.detach(),beta=.25)
        loss=-policy+2*rank+coeff[0]*field+coeff[1]*teacher
        opt.zero_grad(set_to_none=True);loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        logs.append([float(policy.detach()),float(teacher.detach()),float(field.detach()),float(g)])
        if s%64==0 or s==a.steps:
            arow=np.asarray(logs);logs=[]
            row=dict(step=s,unique_coverage=len(set(order[:s*a.batch])),means_policy_teacher_field_grad=arow.mean(0).tolist(),
                     max_grad=float(arow[:,-1].max()),seconds=perf_counter()-tic-val_secs)
            if s in (512,1024,a.steps):
                now=perf_counter()
                score=evaluate(net,dev,did,seed,routes,folder/"frames.npz" if s==a.steps else None)
                audit=direction_audit(net,dev,dev_labels,anch)
                row["ranked"]={k:score["ranked"][k]["mean_wsr_bit_s_hz"] for k in ("anchor","primary","selected","upper")}
                row["direction_diagnostic"]=audit
                print(a.loss,seed,s,row["ranked"],audit,flush=True)
                val_secs+=perf_counter()-now
            curve.append(row);write_json(folder/"curve.json",curve)
    torch.save(net.state_dict(),folder/"head.pt")
    score.update(direction_audit=audit,unique_training_frames=len(set(order)),train_seconds=curve[-1]["seconds"],
                 train_draws=len(order),checkpoint_sha256=file_digest(folder/"head.pt"),teacher_seconds=train_teacher_sec)
    write_json(folder/"summary.json",score)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--loss",choices=("wsr","field","teacher","teacheronly"),required=True)
    p.add_argument("--steps",type=int,default=1536);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--seeds",nargs="+",type=int,default=[0]);a=p.parse_args()
    for seed in a.seeds:run(a,seed)
