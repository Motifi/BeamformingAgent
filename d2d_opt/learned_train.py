"""Train and score a hidden-only joint beamformer on the registered train/dev panels."""
import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, dataset_root, file_digest
from d2d_history.data import PROTOCOL_ID, load_routes
from d2d_history.train import batch_data, write_json
from d2d_inkling.wsr import wsr_terms
from .learned import K, ORDERS, LearnedBeamformer, decode, numeric_features, unit
from .learned_spec import calibration_path, dictionary, feature_count
from .learned_projection import probe_loss
from .learned_forecast import table

OUT = ROOT / "results/optimization-v2/learned"
SOURCE = {name:Path(__file__).with_name(name).read_bytes()
          for name in ("learned.py","learned_train.py","learned_spec.py","learned_projection.py","learned_sphere.py","learned_forecast.py","learned_sample.py")}


def score(model, dev, args, folder, save=True):
    rows, arrays, means, covs, noise, weights = [], [], [], [], [], []
    updated, first = {}, {}
    with torch.inference_mode():
        for i,route in enumerate(dev):
            wc = []
            for frames in np.array_split(route.frames,math.ceil(len(route.frames)/args.eval_batch)):
                h,wt,n,_ = batch_data(dev,[(i,f) for f in frames],args.k)
                w,mu,cov = model(h,wt,n,args.eval_refine)
                wc.append(w.cpu().numpy())
                if save:
                    scale = torch.sqrt(n/TX_POWER)
                    means.append((mu*scale[:,None,None,None]).cpu().numpy())
                    covs.append((cov*scale.square()[:,None,None,None,None]).cpu().numpy())
                    noise.extend(n.cpu().tolist())
                    weights.extend(wt.cpu().tolist())
            wc = np.concatenate(wc)
            actual = route.h[route.frames]
            s = score_physical(actual,wc,route.weights,route.noise_w)[1]
            sf = score_physical(actual,np.broadcast_to(wc[:1],wc.shape),route.weights,route.noise_w)[1]
            updated[route.map_id,route.route_id] = float(s.mean())
            first[route.map_id,route.route_id] = float(sf.mean())
            arrays.append((wc,s,sf))
            rows.extend((route.map_id,route.route_id,f) for f in route.frames)
    ids=np.asarray(rows)
    bymap=lambda scores:{str(m):float(np.mean([v for (r,_),v in scores.items() if r==m])) for m in np.unique(ids[:,0])}
    if save:
        fields=dict(map_id=ids[:,0],route=ids[:,1],send_frame=ids[:,2])
        wc,s,sf=[np.concatenate(a) for a in zip(*arrays)]
        np.savez_compressed(folder/"frames.npz",**fields,beam=wc,wsr=s,first_wsr=sf)
        np.savez_compressed(folder/"dev-posterior.npz",**fields,mean=np.concatenate(means),
                            covariance=np.concatenate(covs),noise_w=noise,weights=weights)
    return dict(wsr=mean_wsr_by_map(updated),first_wsr=mean_wsr_by_map(first),frames=len(rows),
                map_wsr=bymap(updated),map_first_wsr=bymap(first))


def objective(actual,w,weight,noise,mean,cov):
    _,rate=wsr_terms(actual,w,weight,noise)
    g=actual*torch.sqrt(TX_POWER/noise)[:,None,None,None]
    # Supervise the actual power projected on the same low-leakage beams.
    v=(w/math.sqrt(TX_POWER)).detach()
    actual_power=torch.einsum("brtp,btp->brt",g,v).abs().square()
    nominal=torch.einsum("brtp,btp->brt",mean,v).abs().square()
    unc=torch.einsum("bti,brtij,btj->brt",v.conj(),cov,v).real.clamp_min(0)
    mask=~torch.eye(8,dtype=torch.bool,device=w.device)
    projection=F.smooth_l1_loss((nominal+unc).log1p()[:,mask],actual_power.log1p()[:,mask])
    return -rate.mean()+.5*projection,rate.mean(),projection


def run(args,train,dev,seed):
    folder=OUT/args.name/f"seed-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model=LearnedBeamformer(args.context,args.risk,args.k,args.adapter,args.projection,args.implicit,args.enhanced,getattr(args,"samples",0)).cuda().eval()
    if args.restore:
        ck=torch.load(args.restore,map_location="cpu",weights_only=True)
        assert model.backbone.revision == ck["revision"]
        model.tokenizer.load_state_dict(ck["tokenizer"])
        model.head.load_state_dict(ck["head"])
        if ck.get("forecast") and model.forecast is not None:
            model.forecast.load_state_dict(ck["forecast"])
        if ck.get("adapters"):
            model.backbone.load_adapter_state_dict(ck["adapters"])
    params=list(model.tokenizer.parameters())+list(model.head.parameters())
    groups=[dict(params=params,lr=args.lr)]
    if args.adapter=="lora":
        adapter_params=list(model.backbone.lora_parameters())
        groups.append(dict(params=adapter_params,lr=.0001))
        params=params+adapter_params
    optim=torch.optim.AdamW(groups)
    keys=np.array([(r,f) for r,route in enumerate(train) for f in route.frames])
    rng=np.random.default_rng(seed)
    count=args.steps*args.batch
    indices=np.concatenate([rng.permutation(len(keys)) for _ in range(max(1,math.ceil(count/len(keys))))])[:count]
    selected=keys[indices]
    reg=dict(protocol=PROTOCOL_ID,seed=seed,history=args.k,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             source_sha256={name:hashlib.sha256(content).hexdigest() for name,content in SOURCE.items()},
             calibration_sha256=file_digest(table(args.k) if args.enhanced else calibration_path(args.k,args.risk)),trainable_parameters=sum(p.numel() for p in params),
             forecast_dictionary=("train-fitted residual transfer, FB4 base, AR6, FB5, six-frame FB3 and four-frame FB3"
                                  if args.enhanced and args.k==8 else
                                  "backtest-weighted multiscale mean and five local-horizon forecasts"
                                  if args.enhanced else dictionary(args.k)),
             solver=(f"Mean conditional WSR of {args.samples} fixed antithetic Sobol complex Gaussian samples"
                     if getattr(args,"samples",0) else "Coherent signal and expected interference from first and second moments"),
             initialization="MRT, regularized leakage and moment-selected top four of 420 protected starts",
             train_frames=len(keys),data_root=str(dataset_root()),draw_sha256=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest())
    write_json(folder/"config.json",reg)
    for filename,content in SOURCE.items():
        (folder/filename).write_bytes(content)
    with torch.inference_mode():
        h,wt,n,_=batch_data(dev,[(0,dev[0].frames[0])],args.k)
        f=numeric_features(h,wt,n,model.forecast)
        z=model.encode(h,wt,n)
        decoded=decode(z,model.head.final_norm,feature_count(args.k))
        w=model.head(z,2)[0]
        err=(decoded-f).abs()
        audit=dict(max_feature_error=err.max().item(),mean_feature_error=err.mean().item(),
                   power_rel_error=(w.abs().square().sum(-1)/TX_POWER-1).abs().max().item(),
                   hidden_shape=list(z.shape),numeric_digits_over_two_quanta=int((err>2/8192).sum()))
        print("audit",audit,flush=True)
        write_json(folder/"audit.json",audit)
    t0=perf_counter()
    curve=[]
    log=[]
    validations=[]
    validation_seconds=0.
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        if step in getattr(args,"dev_marks",()):
            at=perf_counter()
            train_elapsed=at-t0-validation_seconds
            result=score(model,dev,args,folder,save=False)
            validation_seconds+=perf_counter()-at
            validations.append(dict(step=step,draws=step*args.batch,
                                    unique_frames=len(np.unique(indices[:step*args.batch])),
                                    train_seconds=train_elapsed,
                                    **result))
            write_json(folder/"development-curve.json",validations)
            print("dev-curve",seed,step,result["wsr"],flush=True)
        h,wt,n,target=batch_data(train,selected[step*args.batch:(step+1)*args.batch],args.k)
        optim.zero_grad(set_to_none=True)
        w,mu,cov=model(h,wt,n,args.train_refine)
        loss,rate,proj=objective(target,w,wt,n,mu,cov)
        if args.projection:
            loss=loss+args.probe_weight*probe_loss(target,mu,cov,n)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        log.append([float(rate.detach()),float(proj.detach()),float(gn)])
        if (step+1)%min(16,args.steps)==0 or step==args.steps-1:
            stats=np.mean(log,axis=0).tolist()
            curve.append(dict(step=step+1,train_wsr=stats[0],projection_loss=stats[1],grad_norm=stats[2],seconds=perf_counter()-t0))
            write_json(folder/"curve.json",curve)
            print("train",seed,step+1,curve[-1],flush=True)
            log=[]
    torch.cuda.synchronize()
    train_seconds=perf_counter()-t0-validation_seconds
    tmp=folder/"checkpoint.tmp"
    torch.save(dict(tokenizer=model.tokenizer.state_dict(),head=model.head.state_dict(),revision=model.backbone.revision,
                    adapters=model.backbone.adapter_state_dict(),
                    forecast=model.forecast.state_dict() if model.forecast is not None else {}),tmp)
    tmp.replace(folder/"checkpoint.pt")
    metrics=score(model,dev,args,folder)
    if getattr(args,"dev_marks",()):
        validations.append(dict(step=args.steps,draws=count,unique_frames=len(np.unique(indices)),
                                train_seconds=train_seconds,**metrics))
        write_json(folder/"development-curve.json",validations)
    metrics.update(seed=seed,train_seconds=train_seconds,total_seconds=perf_counter()-t0,train_draws=count,
                   unique_train_frames=int(len(np.unique(indices))),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   device=torch.cuda.get_device_name(),checkpoint_sha256=file_digest(folder/"checkpoint.pt"),backbone=model.backbone.describe())
    write_json(folder/"metrics.json",metrics)
    print("dev",seed,metrics,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--steps",type=int,default=0)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--eval-batch",type=int,default=16)
    p.add_argument("--train-refine",type=int,default=3)
    p.add_argument("--eval-refine",type=int,default=16)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--restore",type=Path)
    p.add_argument("--context",choices=["lfm","identity","suffix"],default="lfm")
    p.add_argument("--risk",action="store_true")
    p.add_argument("--k",type=int,nargs="+",choices=[1,4,8,16,24],default=[8])
    p.add_argument("--adapter",choices=["frozen","lora"],default="frozen")
    p.add_argument("--projection",action="store_true")
    p.add_argument("--implicit",action="store_true")
    p.add_argument("--enhanced",action="store_true")
    p.add_argument("--samples",type=int,choices=[0,8,16,32,64],default=0)
    p.add_argument("--probe-weight",type=float,default=2.)
    p.add_argument("--dev-marks",nargs="+",type=int,default=[])
    args=p.parse_args()
    torch.set_num_threads(2)
    dev=load_routes("dev")
    train=load_routes("train")
    ks=args.k
    name=args.name
    for k in ks:
        args.k=k
        args.name=name+f"-k{k}" if len(ks)>1 else name
        for seed in args.seeds:
            run(args,train,dev,seed)


if __name__=="__main__":
    main()
