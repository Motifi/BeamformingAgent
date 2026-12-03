"""Apply the matched generated displacements at every causal scenario solution, with equal budgets."""
import argparse
import json
import math
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam_joint_bank import source
from .v3_coordinate_field import evaluate_bank
from .v3_joint_calibration import OUT as CAL,CalibratedRate
from .v4_multibeam import Mixture,proposals,noise_design,physical_features
from .v4_multibeam_train import OUT,V3,BASE,Utility,utility_features


def true_scores(h,w,weight,noise):
    p=abs(np.einsum("brtp,bctp->bcrt",h.astype(complex),w,optimize=True))**2
    i=np.arange(8);s=p[:,:,i,i].copy();p[:,:,i,i]=0.
    return (weight[:,None]*np.log2(1+s/(noise[:,None,None]+p.sum(-1)))).sum(-1)


@torch.no_grad()
def run(seed,run_name,draws,bank_tag):
    start=perf_counter();torch.set_num_threads(1)
    folder=OUT/run_name/f"seed-{seed}"
    x,ids,wt,noise=source(seed,"dev")
    with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"]);worlds=z["samples"]
    mu=worlds.mean(1);err=worlds-mu[:,None]
    q=noise_design(draws,seed+1209)
    def physical(name):
        with np.load(V3/f"beam-blend/seed-{seed}/{name}.npz") as z:
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1))
            return z["beam"],z["wsr"]
    champion,champ_wsr=physical("learned-polished");control,control_wsr=physical("matched-wmmse")
    bp=OUT/f"banks/seed-{seed}/development.npz" if bank_tag=="402" else V3/f"mixed-solver/seed-{seed}/candidates.npz"
    with np.load(bp) as z:np.testing.assert_array_equal(ids,z["ids"]);bank=z["beam"]
    bank=np.concatenate([bank,champion[:,None]],1)
    reference=None
    if bank_tag=="402":
        with np.load(V3/f"full-ranking/seed-{seed}/diagnostic.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"]);reference=z["full_upper"]
    ctx=np.load(BASE/f"cache-{seed}/dev/ctx.npy",mmap_mode="r")
    ctx=np.asarray(ctx,dtype=np.float32).reshape(len(ctx),8,8,32,32).mean(-1)
    pack=lambda z,dtype:torch.as_tensor(z,device="cuda",dtype=dtype)
    models={};utils={}
    for mode in ("population","single","random"):
        net=Mixture(243).cuda();tag=mode if mode=="single" else "population"
        net.load_state_dict(torch.load(folder/f"{tag}.pt",weights_only=True));net.eval();models[mode]=net
        util=Utility(36).cuda();util.load_state_dict(torch.load(folder/f"{mode}-utility.pt",weights_only=True));util.eval();utils[mode]=util
    state=torch.load(CAL/f"s8-t512/seed-{seed}/model.pt",map_location="cpu",weights_only=True)
    cal=CalibratedRate(state["channels"]).eval();cal.load_state_dict(state["parameters"])
    routes=load_routes("dev")
    record={m:{} for m in models};frame_offset=0;max_oracle_error=0.;power_error=0.
    def append(m,k,v):record[m].setdefault(k,[]).append(v)
    for r in routes:
        for fs in np.array_split(r.frames,10):
            sl=slice(frame_offset,frame_offset+len(fs));frame_offset=sl.stop;b=len(fs)
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            def prep(start,end):
                n=end-start
                tile=lambda y,dt:pack(y,dt)[:,None].expand(-1,n,*y.shape[1:]).reshape(b*n,*y.shape[1:])
                hist=tile(x[sl],torch.complex64);ct=tile(ctx[sl],torch.float32)
                point=tile(mu[sl],torch.complex64);error=tile(err[sl,1::4],torch.complex64)
                an=pack(bank[sl,start:end]/math.sqrt(TX_POWER),torch.complex64).reshape(b*n,8,4);weight=tile(wt[sl],torch.float32)
                loc,a,ph,root,inv,sens=physical_features(hist,point,error,an,weight,ct)
                data=dict(worlds=point[:,None]+error,weight=weight)
                return loc,a,ph,inv,sens,data
            tmp={m:dict(beam=[],raw=[],learn=[]) for m in models}
            for j in range(0,bank.shape[1],24):
                end=min(j+24,bank.shape[1]);n=end-j
                loc,a,ph,inv,sens,d=prep(j,end)
                for mode,net in models.items():
                    o=net(loc,a,sens);w=proposals(o,a,ph,inv,q,mode)
                    f,prior=utility_features(d,slice(None),w)
                    u=utils[mode](f,prior);expected=f[:,0:1,:,0]
                    scores0=((prior+expected)*d["weight"][:,None]).sum(-1)
                    scores1=((.5*(prior+u)+expected)*d["weight"][:,None]).sum(-1)
                    tmp[mode]["beam"].append(w.reshape(b,-1,8,4).cpu().numpy()*math.sqrt(TX_POWER))
                    tmp[mode]["raw"].append(scores0.reshape(b,-1).cpu().numpy())
                    tmp[mode]["learn"].append(scores1.reshape(b,-1).cpu().numpy())
            pos=np.arange(b)[:,None]
            decisions={}
            for mode,col in tmp.items():
                ws,raw,learn=(np.concatenate(col[k],axis=1) for k in ("beam","raw","learn"))
                ac=(bank.shape[1]-1)*(draws+2)
                top=np.concatenate([np.full((b,1),ac),np.argsort(-raw,axis=1)[:,:24],np.argsort(-learn,axis=1)[:,:24]],1)
                test=ws[pos,top]
                pred=0.
                for j in range(0,64,8):
                    w=pack(test/math.sqrt(TX_POWER),torch.complex64);h=pack(worlds[sl,j:j+8],torch.complex64)
                    power=torch.einsum("bsrtp,bntp->bnsrt",h,w).abs().square()
                    sig=power.diagonal(dim1=-2,dim2=-1)
                    den=1+power.masked_fill(torch.eye(8,device="cuda",dtype=torch.bool),0).sum(-1)
                    pred+=(torch.log2(1+sig/den).mean(2)*pack(wt[sl],torch.float32)[:,None]).sum(-1).cpu().numpy()/8
                learned=evaluate_bank(cal,x[sl],mu[sl],err[sl],wt[sl],test)
                pick=top[np.arange(b),(.5*(pred+learned)).argmax(1)]
                decisions[mode]=(ws,{"empirical":raw.argmax(1),"local":learn.argmax(1),"champion_or_calibrated":pick})
            # Every branch has selected an index from causal information before reading H[f].
            for mode,(ws,chosen) in decisions.items():
                truth=true_scores(r.h[fs],ws,np.broadcast_to(r.weights,(b,8)),np.full(b,r.noise_w))
                orig=truth[:,::draws+2]
                if reference is not None:
                    max_oracle_error=max(max_oracle_error,float(abs(orig[:,:-1].max(1)-reference[sl]).max()))
                power_error=max(power_error,float(abs((abs(ws.astype(complex))**2).sum(-1)-TX_POWER).max()))
                append(mode,"base_oracle",orig.max(1));append(mode,"upper",truth.max(1))
                append(mode,"true_wsr",truth.astype(np.float32))
                append(mode,"oracle_index",truth.argmax(1));append(mode,"oracle_beam",ws[np.arange(b),truth.argmax(1)])
                for tag,ix in chosen.items():
                    append(mode,tag,truth[np.arange(b),ix]);append(mode,tag+"_index",ix);append(mode,tag+"_beam",ws[np.arange(b),ix])
        print("EXPAND",seed,frame_offset,round(perf_counter()-start,1),flush=True)
    summary={};old=aggregate(ids[:,0],ids[:,1],control_wsr)
    base=aggregate(ids[:,0],ids[:,1],champ_wsr)
    for mode,rows in record.items():
        arr={k:np.concatenate(v) for k,v in rows.items()}
        name=f"expanded{bank_tag}-n{draws}-{mode}"
        save_npz(folder/(name+".npz"),ids=ids,**arr)
        scores={k:aggregate(ids[:,0],ids[:,1],arr[k]) for k in ("base_oracle","upper","empirical","local","champion_or_calibrated")}
        summary[mode]=dict(scores=scores,versus_control=paired_maps([scores["champion_or_calibrated"]["map_wsr"]],old["map_wsr"]),
            versus_champion=paired_maps([scores["champion_or_calibrated"]["map_wsr"]],base["map_wsr"]))
    if power_error>2e-9 or max_oracle_error>.001:raise ValueError(("Physical bank replay",power_error,max_oracle_error))
    write_json(folder/f"expanded{bank_tag}-n{draws}.json",dict(seed=seed,base_candidates=bank.shape[1],
        per_base_beams=draws+2,count=bank.shape[1]*(draws+2),seconds=perf_counter()-start,methods=summary,
        max_original_bank_oracle_replay_error=max_oracle_error,max_all_candidates_power_error_w=power_error))
    print("EXPANDED",{m:{k:round(v["mean_wsr_bit_s_hz"],5) for k,v in q["scores"].items()} for m,q in summary.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--run",default="chart-fixed-t1024");p.add_argument("--draws",type=int,default=12)
    p.add_argument("--bank",choices=["196","402"],default="402");a=p.parse_args();run(a.seed,a.run,a.draws,a.bank)
