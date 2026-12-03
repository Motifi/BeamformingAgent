"""Train and compare a conditional mixture of beam-space WMMSE teacher displacements."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes,PROTOCOL_ID
from d2d_history.statistics import paired_maps
from .learned import refine
from .v3_beam import rates
from .v3_beam_joint_bank import source
from .v4_multibeam import Mixture,physical_features,encode_target,decode,noise_design,nll,proposals


OUT=ROOT/"results/optimization-v4/multibeam"
V3=ROOT/"results/optimization-v3"
BASE=V3/"beam"
POLICIES=("population","random","single")


@torch.no_grad()
def prepare(seed,split,domain):
    x,ids,wt,noise=source(seed,split)
    last=BASE/f"cache-{seed}"/split
    np.testing.assert_array_equal(ids,np.load(last/"ids.npy"))
    ctx=np.load(last/"ctx.npy",mmap_mode="r")
    d0=BASE/"joint40/seed-0"/split
    if domain=="joint":
        np.testing.assert_array_equal(ids,np.load(d0/"ids.npy"))
        if not np.load(d0/"valid.npy").all():raise ValueError("Incomplete strong training anchor")
        m,e,a=[np.load(d0/(k+".npy"),mmap_mode="r") for k in ("mu","innov","anchor")]
    else:
        if split!="dev":raise ValueError("Only developer data may use the archived issued decision")
        with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"]);world=z["samples"];m=world.mean(1);e=world[:,1::4]-m[:,None]
        with np.load(V3/f"beam-blend/seed-{seed}/learned-polished.npz") as z:
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1))
            a=z["beam"]/math.sqrt(TX_POWER)
    tensor=lambda x:torch.from_numpy(np.array(x,copy=True)).cuda()
    data={};teacher_error=[];teacher_gain=[]
    upper_truth=np.load(last/"truth.npy",mmap_mode="r") if split=="train" else None
    trw=np.load(last/"true_weight.npy",mmap_mode="r") if split=="train" else None
    for j in range(0,len(ids),48):
        sl=slice(j,j+48)
        hist,mu,innov,anchor,weight=(tensor(v[sl]).to(dtype) for v,dtype in ((x,torch.complex64),(m,torch.complex64),
            (e,torch.complex64),(a,torch.complex64),(wt,torch.float32)))
        context=tensor(ctx[sl]).float().unflatten(-1,(32,32)).mean(-1)
        local,unit,phase,root,inverse,sens=physical_features(hist,mu,innov,anchor,weight,context)
        add=dict(feat=local.half(),anchor=unit,phase=phase,inverse=inverse,sens=sens,
            worlds=mu[:,None]+innov,weight=weight)
        if split=="train":
            y=tensor(upper_truth[sl]);ww=tensor(trw[sl]);z=y.to(torch.complex128);an=anchor.to(z.dtype)
            an=an/torch.linalg.vector_norm(an,dim=-1,keepdim=True)
            gram=z.conj().unsqueeze(-1)*z.unsqueeze(-2)
            target,_=refine(gram,z,ww.double(),an[:,None],12,True)
            target=target[:,0].to(torch.complex64)
            code=encode_target(unit,phase,root,target)
            recovered=decode(unit,phase,inverse,code[:,None])[:,0]
            align=(recovered.conj()*target).sum(-1,keepdim=True)
            teacher_error.append(float((recovered*align/align.abs().clamp_min(1e-20)-target).abs().max()))
            ascore=(rates(y,anchor[:,None])*ww[:,None]).sum(-1)
            tscore=(rates(y,target[:,None])*ww[:,None]).sum(-1)
            teacher_gain.extend((tscore-ascore)[:,0].tolist())
            add.update(target=code,truth=y,true_weight=ww)
        for k,v in add.items():data.setdefault(k,[]).append(v)
    out={k:torch.cat(v) for k,v in data.items()}
    if not all(torch.isfinite(v).all() for v in out.values()):raise ValueError("Invalid primitive")
    return out,ids,dict(teacher_mean_gain=float(np.mean(teacher_gain)) if teacher_gain else None,
        max_gauge_aligned_teacher_chart_error=max(teacher_error) if teacher_error else None)


def selected(d,index):
    return (d["feat"][index].float(),d["anchor"][index],d["sens"][index])


def generate(net,d,idx,q,mode):
    o=net(*selected(d,idx))
    return o,proposals(o,d["anchor"][idx],d["phase"][idx],d["inverse"][idx],q,mode)


def curve_ids(n,steps,batch,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*batch/n))])[:steps*batch].reshape(steps,batch)


def fit_generator(d,seed,a,mode):
    torch.manual_seed(seed)
    net=Mixture(d["feat"].shape[-1]).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.002)
    visits=curve_ids(len(d["feat"]),a.steps,a.batch,seed+811)
    q=noise_design(12,seed+951);curve=[];history=[];t=perf_counter()
    for step,v in enumerate(visits,1):
        ix=torch.as_tensor(v,device="cuda");out,w=generate(net,d,ix,q,mode)
        actual=(rates(d["truth"][ix],w)*d["true_weight"][ix,None]).sum(-1)
        gain=actual[:,1:]-actual[:,:1]
        objective=.51*gain.max(1).values.mean()+.33*gain[:,0].mean()+.16*gain.mean()
        teacher=d["target"][ix]
        density=nll(out,teacher)
        loss=-objective+.19*density
        optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        if step==1:
            gradients={key:float(layer.weight.grad.norm()) for key,layer in (("link",net.link[0]),("distribution",net.out),("context",net.receiver))}
            if min(gradients.values())<=0:raise ValueError(gradients)
        optimizer.step();history.append([float(objective.detach()),float(density.detach()),float(grad)])
        if step%128==0 or step==len(visits):
            curve.append(dict(step=step,objective_nll_grad=np.mean(history,axis=0).tolist()));history=[]
    return net,dict(seconds=perf_counter()-t,steps=len(visits),seen=int(visits.size),unique_frames=len(np.unique(visits)),
        first_gradient_norms=gradients,curve=curve,parameter_count=sum(p.numel() for p in net.parameters()))


@torch.no_grad()
def utility_features(d,idx,w):
    h=d["worlds"][idx];wt=d["weight"][idx];eye=torch.eye(8,device=w.device,dtype=torch.bool)
    field=torch.einsum("bsrtp,bntp->bnsrt",h,w)
    p=field.abs().square();s=p.diagonal(dim1=-2,dim2=-1);i=1+p.masked_fill(eye,0).sum(-1)
    r=torch.log2(1+s/i);expected=r.mean(2)
    logS=torch.log1p(s);logI=i.log()
    z=[expected,r.std(2),logS.mean(2),logI.mean(2),logS.std(2),logI.std(2),
        r.amin(2),r.amax(2),logI.amax(2)]
    absolute=torch.stack(z,-1)
    links=torch.log1p(p).mean(2)
    # Projector distance is invariant to independent per-Tx beam phases.
    dot=(w.conj()*w[:,:1]).sum(-1)
    dist=(1-dot.abs().square().clamp_max(1)).sqrt()
    f=torch.cat([absolute,absolute-absolute[:,:1],links-links[:,:1],links,dist[...,None],
        wt[:,None,:,None].expand(-1,w.shape[1],-1,-1)],-1)
    return f,expected-expected[:,:1]


class Utility(nn.Module):
    def __init__(self,inputs):
        super().__init__()
        self.layer=nn.Sequential(nn.Linear(inputs,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.layer[-1].weight);nn.init.zeros_(self.layer[-1].bias)
    def forward(self,f,prior):
        x=self.layer(f).squeeze(-1)
        return prior+x-x[:,:1]


def fit_utility(net,d,seed,a,mode):
    torch.manual_seed(seed+155);q=noise_design(16,seed+187)
    vis=curve_ids(len(d["feat"]),a.utility_steps,a.batch,seed+177)
    util=Utility(36).cuda()
    optim=torch.optim.AdamW(util.parameters(),lr=.001,weight_decay=.005);start=perf_counter();curve=[]
    for k,y in enumerate(vis,1):
        ix=torch.as_tensor(y,device="cuda")
        with torch.no_grad():
            _,w=generate(net,d,ix,q,mode)
            f,prior=utility_features(d,ix,w);actual=rates(d["truth"][ix],w)
            target=actual-actual[:,:1]
        pred=util(f,prior)
        loss=F.smooth_l1_loss(pred,target,beta=.18)
        diff=((pred-target)*d["true_weight"][ix,None]).sum(-1)
        loss+=.15*F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.4)
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(util.parameters(),3.);optim.step()
        if k%128==0 or k==len(vis):curve.append([k,float(loss.detach())])
    return util,dict(seconds=perf_counter()-start,steps=len(vis),seen=int(vis.size),unique_frames=len(np.unique(vis)),curve=curve)


@torch.no_grad()
def evaluate(net,util,d,ids,seed,a,mode,folder,domain):
    q=noise_design(a.draws,seed+1209);saved=[];choices={};scores=[]
    for j in range(0,len(ids),12):
        sl=slice(j,j+12);_,w=generate(net,d,sl,q,mode)
        f,prior=utility_features(d,sl,w);learned=util(f,prior)
        wt=d["weight"][sl,None];score0=(prior*wt).sum(-1);score1=(learned*wt).sum(-1)
        for key,score in (("empirical",score0),("learned",score1),("mixed",.5*(score0+score1))):
            choices.setdefault(key,[]).append(score.argmax(-1).cpu().numpy())
        scores.append(torch.stack([score0,score1],1).cpu().numpy())
        saved.append(w.cpu().numpy()*math.sqrt(TX_POWER))
    beams=np.concatenate(saved);scores=np.concatenate(scores)
    true=[];offset=0
    for r in load_routes("dev"):
        fs=r.frames;sl=slice(offset,offset+len(fs));offset=sl.stop
        np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
        true.append(np.stack([score_physical(r.h[fs],beams[sl,j],r.weights,r.noise_w)[1] for j in range(beams.shape[1])],-1))
    truth=np.concatenate(true);pos=np.arange(len(ids));choices={k:np.concatenate(v) for k,v in choices.items()}
    policies=dict(anchor=truth[:,0],central=truth[:,1],upper=truth.max(-1),**{k:truth[pos,v] for k,v in choices.items()})
    records={k:aggregate(ids[:,0],ids[:,1],v) for k,v in policies.items()}
    with np.load(V3/f"beam-blend/seed-{seed}/matched-wmmse.npz") as z:
        np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1))
        ctl=aggregate(ids[:,0],ids[:,1],z["wsr"])
    dest=folder/f"{domain}-{mode}.npz"
    save_npz(dest,ids=ids,beams=beams,true_wsr=truth,conditional_scores=scores,**{k+"_choice":v for k,v in choices.items()})
    result=dict(rows=records,against_strong=paired_maps([records["mixed"]["map_wsr"]],ctl["map_wsr"]),
        versus_anchor=paired_maps([records["mixed"]["map_wsr"]],records["anchor"]["map_wsr"]),
        oracle_vs_anchor=paired_maps([records["upper"]["map_wsr"]],records["anchor"]["map_wsr"]),
        max_power_error_w=float(np.max(abs((abs(beams.astype(complex))**2).sum(-1)-TX_POWER))))
    write_json(folder/f"{domain}-{mode}.json",result)
    print("DEV",seed,domain,mode,{k:round(z["mean_wsr_bit_s_hz"],5) for k,z in records.items()},flush=True)
    return result


def run(seed,a):
    folder=OUT/(a.name or f"steps{a.steps}-samples{a.draws}")/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    t=perf_counter();train,ids,info=prepare(seed,"train","joint")
    print("TRAIN DATA",seed,len(ids),info,round(perf_counter()-t,2),flush=True)
    dev={k:prepare(seed,"dev",k)[:2] for k in ("joint","champion")}
    results={};logs={}
    for mode in ("population","single"):
        file=folder/f"{mode}.pt"
        net,logs[mode]=fit_generator(train,seed,a,mode)
        torch.save(net.state_dict(),file)
        for method in (("population","random") if mode=="population" else ("single",)):
            util,cost=fit_utility(net,train,seed,a,method);logs[method+"_utility"]=cost
            torch.save(util.state_dict(),folder/f"{method}-utility.pt")
            for domain,(d,idsdev) in dev.items():results[domain+"_"+method]=evaluate(net,util,d,idsdev,seed,a,method,folder,domain)
    write_json(folder/"summary.json",dict(protocol=PROTOCOL_ID,seed=seed,train_frames=len(ids),train_maps=len(np.unique(ids[:,0])),
        dev_frames=624,inputs="Full chronological decoded K24 hidden-state history, pooled hidden contexts, causal forecast/innovations, causal strong anchor and weights.",
        teacher="12 single-sample WMMSE updates on training targets, CP3 geodesic logarithm, causal interference-curvature chart",
        modes=5,candidates=a.draws+2,train_data=info,logs=logs,results=results,seconds=perf_counter()-t,
        train_cache_source_sha256=file_digest(BASE/f"cache-{seed}/train/manifest.json"),source_sha256={p.name:file_digest(p) for p in (Path(__file__),Path(__file__).with_name("v4_multibeam.py"))}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=[0]);p.add_argument("--steps",type=int,default=1024)
    p.add_argument("--utility-steps",type=int,default=768);p.add_argument("--batch",type=int,default=32)
    p.add_argument("--draws",type=int,default=64);p.add_argument("--lr",type=float,default=.00065)
    p.add_argument("--name",help="Distinct training run archive")
    args=p.parse_args()
    for s in args.seeds:run(s,args)
