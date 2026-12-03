"""Evaluate joint training-route K24 candidates and causal selectors on development CSI."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, batch, save_npz, write_json
from d2d_history.data import PROTOCOL_ID, load_routes
from d2d_history.statistics import paired_maps
from .portfolio import ConditionalObjective, conventional, protected_candidates, top_candidates
from .predict_doppler import predict
from .rate_rank import Ranker, projections, rate, rx_features
from .v3_direction import OUT, EPS, DirectionNet, aligned, correction


OLD=ROOT/"results/optimization-v2"
CONTROL=OLD/"empirical-risk-k24/dev-scale1-n64-steps64/beams-64.npz"
RANKED=OLD/"rank-transfer-hidden-multiscale-implicit-t1024-k24"
POST=OLD/"prediction/k24-multiscale-2.0-1e-05-backtest-risk/dev-posterior.npz"
IDS=np.arange(8)
SQRT_P=np.sqrt(TX_POWER)


def canonical_order(meta):
    """Match direct links and rank cross-links within Tx by observed power."""
    strength=meta[...,0].copy()
    strength[:,IDS,IDS]=np.inf
    rx=np.argsort(-strength,axis=1,kind="stable")
    power=np.take_along_axis(meta[...,0],rx,axis=1)
    tx=np.argsort(-(power[:,0]+.5*power[:,1]+.25*power[:,2]),axis=1,kind="stable")
    order=(rx*8+IDS).transpose(0,2,1)
    order=np.take_along_axis(order,tx[...,None],axis=1).reshape(len(meta),64)
    packed=np.take_along_axis(meta.reshape(len(meta),64,3),order[...,None],axis=1)
    descriptor=packed.reshape(-1,8,8,3)[:,:,:4].reshape(len(meta),-1)
    return order,descriptor


def corrected_center(data,net):
    feat=data["f"]
    d=data["d"]
    rho=np.exp(data["meta"][...,1])
    center=feat[...,192:200].copy().reshape(*d.shape,2)
    center=(center[...,0]+1j*center[...,1])/rho[...,None]
    delta=correction(net,feat,d)
    new=center+delta
    new*=np.linalg.norm(center,axis=-1,keepdims=True)/np.maximum(np.linalg.norm(new,axis=-1,keepdims=True),EPS)
    return center,new


def joint_library(net,dev):
    with np.load(OUT/"train.npz") as z:
        data={k:z[k] for k in ("f","d","meta","ids","error")}
    train_ids=data["ids"]
    old,new=corrected_center(data,net)
    error=aligned(old+data["error"],new)-new
    error*=np.minimum(1.,12./np.maximum(np.linalg.norm(error,axis=-1,keepdims=True),EPS))
    order,desc=canonical_order(data["meta"])
    bank=np.take_along_axis(error.reshape(-1,64,4),order[...,None],axis=1)
    dev_order,dev_desc=canonical_order(dev["meta"])
    loc=desc.mean(0)
    scale=desc.std(0).clip(.2,None)
    tree=cKDTree(np.clip((desc-loc)/scale,-5,5))
    neigh=tree.query(np.clip((dev_desc-loc)/scale,-5,5),k=640,workers=1)[1]
    routes=np.unique(train_ids[:,:2],axis=0,return_inverse=True)[1].flatten()
    # Keep one joint frame from each of the 64 nearest different training routes.
    index=[]
    for row in neigh:
        _,pos=np.unique(routes[row],return_index=True)
        chosen=row[np.sort(pos)[:64]]
        if len(chosen)!=64:
            raise ValueError("Insufficient distinct training routes for joint analogues")
        index.append(chosen)
    index=np.stack(index)
    inverse=np.argsort(dev_order,axis=1)
    canonical=bank[index]
    residual=np.take_along_axis(canonical,inverse[:,None,:,None],axis=2)
    center,pred=corrected_center(dev,net)
    norm=(dev["rho"]*dev["scale"])[...,None]*dev["frame"]
    mean=dev["mu"]+(pred-center)*norm
    errors=residual.reshape(len(dev_order),64,8,8,4)*norm[:,None]
    return mean,errors,train_ids[index]


def objective(samples,weights):
    mean=samples.mean(1)
    err=samples-mean[:,None]
    cov=np.einsum("bsrti,bsrtj->brtij",err.conj(),err,optimize=True)/samples.shape[1]
    return ConditionalObjective(mean,cov,weights,samples.shape[1],samples=samples),mean,cov


def propose(samples,weights,steps,protected=5):
    obj,mean,cov=objective(samples,weights)
    starts=top_candidates(obj,protected_candidates(mean,cov,weights),protected)
    starts=np.concatenate([starts,conventional(mean)],axis=1)
    return next(obj.trajectories(starts,[steps],all_starts=True))[1]


def candidate_sets(mean,err,weight,anchors):
    base=propose(mean[:,None]+err[:,::2],weight,20,8)
    parts=[base]
    # Each scenario is a complete innovation observed on one training route.
    # A shared scenario moves all interfering links before forming a joint beam.
    for j in (0,2,4,6,8,10):
        local=mean[:,None]+.8*err[:,j:j+1]+.35*err[:,12:28:4]
        parts.append(propose(local,weight,10,3))
    new=np.concatenate(parts,axis=1)
    obj,_,_=objective(mean[:,None]+err[:,1::2],weight)
    ranked=obj.evaluate(new/SQRT_P,False)
    top=new[np.arange(len(new))[:,None],np.argsort(-ranked,axis=1)[:,:4]]
    hybrid=[]
    for t in IDS:
        w=np.broadcast_to(anchors[:,1:2],top.shape).copy()
        w[:,:,t]=top[:,:,t]
        hybrid.append(w)
    warm_obj,_,_=objective(mean[:,None]+err[:,::2],weight)
    warm=next(warm_obj.trajectories(anchors/SQRT_P,[12],all_starts=True))[1]
    return np.concatenate([new,anchors,warm,*hybrid],axis=1),new.shape[1]


def conditional_and_rank(x,mu,cov,beam,weight,ranker):
    """Frozen ranker features use only observed histories, covariance and candidate beams."""
    w=beam/SQRT_P
    obj=ConditionalObjective(mu,cov,weight,32)
    last=x[:,-8:]
    short=predict(last,("fb",5,.0001))
    shorter=predict(x[:,-4:],("fb",3,1e-7))
    predicted=[projections(h,w) for h in (mu,short,shorter)]
    feat=[rx_features(p) for p in predicted]
    feat.extend(rx_features(projections(x[:,j],w)) for j in (-1,-2,-4))
    cross=np.einsum("bkti,brtij,bktj->bkrt",w.conj(),cov,w,optimize=True).real.clip(0)
    feat.extend([rx_features(cross),rx_features(predicted[0]+cross)])
    back=predict(last[:,:-1],("fb",4,1e-5))
    feat.append(rx_features(projections(back,w))-rx_features(projections(last[:,-1],w)))
    sr=np.stack([rate(projections(h,w)) for h in obj.h.swapaxes(0,1)])
    expected=sr.mean(0)
    feat.append(np.stack([expected,sr.std(0),np.quantile(sr,.1,axis=0),np.quantile(sr,.9,axis=0)],-1))
    with torch.inference_mode():
        z=torch.from_numpy(np.concatenate(feat,-1).astype("float32"))
        e=torch.from_numpy(expected.astype("float32"))
        corrected=ranker(z,e).numpy()
    return (expected*weight[:,None]).sum(-1),(corrected*weight[:,None]).sum(-1)


def archived(path,ids):
    with np.load(path) as z:
        np.testing.assert_array_equal(np.column_stack([z[n] for n in ("map_id","route","frame")]),ids)
        return z["beam"]


def run(seed):
    start=perf_counter()
    torch.set_num_threads(2)
    folder=OUT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    if file_digest(folder/"net.pt")!=cfg["net_sha256"]:
        raise ValueError("Changed training checkpoint")
    net=DirectionNet(cfg["features"])
    net.load_state_dict(torch.load(folder/"net.pt",map_location="cpu",weights_only=True))
    net.eval()
    with np.load(OUT/"dev.npz") as z:
        dev={k:z[k] for k in ("f","d","meta","ids","mu","frame","scale","rho")}
    ids=dev["ids"]
    mean,err,neighbors=joint_library(net,dev)
    anchors=np.stack([archived(CONTROL,ids),archived(RANKED/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz",ids)],axis=1)
    with np.load(POST) as z:
        np.testing.assert_array_equal(np.column_stack([z[k] for k in ("map_id","route","frame")]),ids)
        cov=z["covariance"]
    ranker=Ranker(58)
    ranker_path=OLD/f"rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt"
    ranker.load_state_dict(torch.load(ranker_path,map_location="cpu",weights_only=True))
    ranker.eval()
    records={}
    beams_chosen={}
    top_values=[]
    selector_values=[]
    offset=0
    for r in load_routes("dev"):
        gain=np.sqrt(TX_POWER/r.noise_w)
        for fs in np.array_split(r.frames,6):
            sl=slice(offset,offset+len(fs))
            offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            m=mean[sl]*gain
            e=err[sl]*gain
            wt=np.tile(r.weights,(len(fs),1))
            x=batch(r,24,fs)*gain
            pool,n=candidate_sets(m,e,wt,anchors[sl])
            select_obj,_,_=objective(m[:,None]+e[:,1::2],wt)
            joint_score=select_obj.evaluate(pool/SQRT_P,False)
            gaussian,ranked=conditional_and_rank(x,m,cov[sl]*gain**2,pool,wt,ranker)
            scores={"joint":joint_score,"gaussian":gaussian,"ranked":ranked,
                    "combined":.5*(joint_score+ranked)}
            choices={}
            for name,score in scores.items():
                choices["new_"+name]=score[:,:n].argmax(1)
                choices["union_"+name]=score.argmax(1)
            choices["control"]=np.full(len(fs),n)
            choices["v2_ranked"]=np.full(len(fs),n+1)
            # Targets become visible only after all causal decisions are made.
            physical=projections(r.h[fs].astype(np.complex128)/np.sqrt(r.noise_w),pool)
            true=(rate(physical)*wt[:,None]).sum(-1)
            choices["new_hindsight"]=true[:,:n].argmax(1)
            choices["union_hindsight"]=true.argmax(1)
            for name,index in choices.items():
                w=pool[np.arange(len(fs)),index]
                actual=score_physical(r.h[fs],w,wt,r.noise_w)[1]
                np.testing.assert_allclose(actual,true[np.arange(len(fs)),index],atol=1e-7,rtol=1e-8)
                records.setdefault(name,[]).append(actual)
                beams_chosen.setdefault(name,[]).append(w)
            top_values.append(true.astype("float32"))
            selector_values.append(np.stack(list(scores.values()),axis=-1).astype("float32"))
        if offset%156==0:print(seed,offset,"frames",flush=True)
    rates={k:np.concatenate(v) for k,v in records.items()}
    totals={k:aggregate(ids[:,0],ids[:,1],v) for k,v in rates.items()}
    comparisons={k:{r:paired_maps([s["map_wsr"]],totals[r]["map_wsr"]) for r in ("control","v2_ranked")} for k,s in totals.items()}
    save_npz(folder/"dev-beams.npz",map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],
             **{k:np.concatenate(v) for k,v in beams_chosen.items()})
    save_npz(folder/"dev-candidates.npz",ids=ids,neighbors=neighbors,true_wsr=np.concatenate(top_values),
             causal_scores=np.concatenate(selector_values),score_order=list(scores))
    write_json(folder/"development.json",dict(protocol=PROTOCOL_ID,k=24,seed=seed,frames=len(ids),
               standalone_count=n,total_count=pool.shape[1],posterior_samples=64,
               draws_proposal="even analog indices",draws_selection="odd analog indices",
               training_routes_per_query=64,primary_causal_selector="union_combined",
               scores=totals,paired=comparisons,seconds=perf_counter()-start,ranker_sha256=file_digest(ranker_path),
               source_sha256=file_digest(Path(__file__))))
    print(seed,{k:v["mean_wsr_bit_s_hz"] for k,v in totals.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[0])
    for seed in parser.parse_args().seeds:
        run(seed)
