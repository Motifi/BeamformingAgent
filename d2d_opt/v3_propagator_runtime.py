"""Raw-history delivery for the development-selected two-axis propagator scenario policy."""
from time import perf_counter
START=perf_counter()
from .v3_scenario_runtime import ScenarioPolicy
import argparse
import json
from pathlib import Path
import numpy as np
import psutil
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import batch,save_npz,write_json
from d2d_history.data import history,load_routes
from .propagator import guarded_phase,predict
from .propagator_api import Propagator
from .propagator_study import center
from .propagator_seed_centers import folder
from .v3_coordinate_runtime import (OUT,SQRT_P,candidate_inputs,comparison,evaluate_bank,hardware,objective,
                                     percentiles,phase_align,predict_modes,python_cpu_times,score_set)
from .v3_local_risk_api import recolor_innovations
from .v3_scenarios import scenarios


class PropagatorPolicy(ScenarioPolicy):
    def __init__(self,seed,*,decoder=None):
        super().__init__(seed,decoder=decoder)
        self.propagator=Propagator(seed)

    def shift(self,x,noise):
        n=np.broadcast_to(np.asarray(noise,float),(len(x),))
        gain=np.sqrt(TX_POWER/n)[:,None,None,None]
        if self.seed:
            q,p=self.propagator(x,n,normalized=True,return_reference=True)
            return q*gain-p*gain
        # Seed zero was first archived directly in normalized units, without the physical round trip.
        base,sc,g=center(x,n,self.propagator.prior)
        modes=predict(x)
        norm=np.linalg.norm(base,axis=-1)
        u=base/np.maximum(norm[...,None],1e-15)
        aligned=modes*guarded_phase((modes.conj()*base[...,None,:]).sum(-1,keepdims=True))
        delta=aligned-base[...,None,:]
        scale=sc.clip(1e-9)
        delta=(delta-(delta*u[...,None,:].conj()).sum(-1,keepdims=True)*u[...,None,:])/scale[...,None,None]
        delta*=np.minimum(1.,5/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-9))
        groups=(np.rint(g*4).astype(int)+5*np.eye(8,dtype=int)[None])*5+np.searchsorted([.002,.006,.02,.08],scale/np.maximum(norm,1e-9))
        d=(self.propagator.coef[groups][...,None]*delta[...,self.propagator.col,:]).sum(-2)
        return (base+sc[...,None]*d)-base

    def corrected_beam(self,x,wt,noise,old_bank,anchors,shift):
        # The posterior cache and revised scenario scorer used algebraically equal gain expressions.
        # Reproduce both operation orders before taking their difference, as in the development archive.
        cache_gain=np.sqrt(TX_POWER/noise)
        score_gain=SQRT_P/np.sqrt(noise)
        point,err=self.joint.posterior(x,noise_w=noise,normalized=True)
        dop=self.doppler(x,noise_w=noise,normalized=True)
        spatial0=predict_modes(x)
        def make_base(gain):
            original=point*gain
            d=phase_align(dop*gain,original)
            s=phase_align(spatial0,original)
            return original,err*gain,d,s,.5*d+.25*(original+s)
        _,cache_err,_,_,base_cache=make_base(cache_gain)
        prior_err=recolor_innovations(x,base_cache,cache_err,history_normalized=True,posterior_normalized=True)
        cache_samples=base_cache[:,None]+prior_err
        original,e,doppler,spatial,base=make_base(score_gain)
        local=cache_samples-base[:,None]
        mid=base+shift
        extra=scenarios([mid,doppler,spatial],local,wt,anchors)
        bank=np.concatenate([anchors,old_bank,extra],axis=1)
        opt,_,cov=objective(mid[:,None]+local[:,1::2],wt)
        alt=objective(original[:,None]+e[:,1::2],wt)[0]
        raw=opt.evaluate(bank/SQRT_P,False);ref=alt.evaluate(bank/SQRT_P,False)
        pos=np.arange(len(x))[:,None]
        first=np.argsort(-(.75*raw+.25*ref),axis=1,kind="stable")[:,:12]
        polish=next(opt.trajectories(bank[pos,first]/SQRT_P,[32],all_starts=True))[1]
        keep=np.concatenate([np.tile(np.arange(2),(len(x),1)),np.argsort(-raw,axis=1)[:,:20],
                             np.argsort(-ref,axis=1)[:,:20]],axis=1)
        pool=np.concatenate([bank[pos,keep],polish],axis=1)
        if pool.shape[1]!=54 or bank.shape[1]+polish.shape[1]!=402:raise ValueError("Changed candidate budget")
        empirical=opt.evaluate(pool/SQRT_P,False);ordinary=alt.evaluate(pool/SQRT_P,False)
        rank=score_set(candidate_inputs(x,pool),mid,cov,wt,self.hidden.ranker)
        calibrated=evaluate_bank(self.field,x,mid,local,wt,pool)
        return np.ascontiguousarray(pool[np.arange(len(x)),((empirical+ordinary+rank+calibrated)*.25).argmax(1)])

    @torch.inference_mode()
    def __call__(self,observation,weights,noise):
        torch.set_num_threads(2)
        x,mu,cov,wt,anchors=self.decode_and_anchor(observation,weights,noise)
        bank,rank,point,err=self.bank(x,mu,cov,wt,anchors,noise)
        c=self.coordinates(x,cov,wt,point,err,bank,rank)[0]
        u=self.continuous(x,cov,wt,point,err,bank,rank)
        torch.set_num_threads(1)
        return self.corrected_beam(x,wt,noise,bank,np.stack([c,u],axis=1),self.shift(x,noise))


def original_batches(p,r):
    torch.set_num_threads(2)
    def parts(k):return np.array_split(np.arange(len(r.frames)),k)
    raw=[]
    for i in parts(5):
        raw.append(p.decode_and_anchor(batch(r,24,r.frames[i]),np.broadcast_to(r.weights,(len(i),8)).copy(),r.noise_w))
    x,mu,cov,wt,anchors=(np.concatenate(i) for i in zip(*raw,strict=True))
    original=[p.bank(x[i],mu[i],cov[i],wt[i],anchors[i],r.noise_w) for i in parts(6)]
    bank,rank,_,_=(np.concatenate(i) for i in zip(*original,strict=True))
    def joint(i):
        point,err=p.joint.posterior(x[i],noise_w=r.noise_w,normalized=True)
        gain=np.sqrt(TX_POWER/r.noise_w)
        return point*gain,err*gain
    c=np.concatenate([p.coordinates(x[i],cov[i],wt[i],*joint(i),bank[i],rank[i])[0] for i in parts(13)])
    u=np.concatenate([p.continuous(x[i],cov[i],wt[i],*joint(i),bank[i],rank[i]) for i in parts(8)])
    both=np.stack([c,u],axis=1)
    torch.set_num_threads(1)
    shifts=[]
    for k in range(0,len(x),8):
        xx=x[k:k+8]
        # The original global eight-row block crosses this route's last frame.
        # Padding reproduces rowwise GEMM width without accessing any other route.
        pad=np.concatenate([xx,np.repeat(xx[-1:],8-len(xx),axis=0)],axis=0)
        shifts.append(p.shift(pad,r.noise_w)[:len(xx)])
    change=np.concatenate(shifts)
    return np.concatenate([p.corrected_beam(x[i],wt[i],r.noise_w,bank[i],both[i],change[i]) for i in parts(10)])


def run(seed,check_only=False):
    routes=load_routes("dev")
    output=OUT/f"propagator/seed-{seed}";output.mkdir(parents=True,exist_ok=True)
    gold=folder(seed)/"dev-scenarios-corrected.npz"
    with np.load(gold) as z:keys,ref,scores=(z[k] for k in ("ids","mixed_beam","mixed_wsr"))
    lookup={tuple(k):i for i,k in enumerate(keys)}
    torch.set_num_threads(2)
    t=perf_counter();model=PropagatorPolicy(seed);torch.cuda.synchronize();setup=perf_counter()-t
    def deliver(r,f):
        torch.cuda.synchronize();before=perf_counter()
        w=model(history(r.h,f,24)[None],r.weights[None],r.noise_w)[0]
        torch.cuda.synchronize()
        return w,1000*(perf_counter()-before)
    if not check_only:
        _,first=deliver(routes[0],26);startup=perf_counter()-START
        warm=[deliver(routes[0],f)[1] for f in (27,28)]
        hw=hardware();others=python_cpu_times();psutil.cpu_percent()
        ids=[];times=[];beams=[];ws=[];idx=[]
        for r in routes:
            w,ms=deliver(r,44)
            key=(r.map_id,r.route_id,44)
            ids.append(key);idx.append(lookup[key]);beams.append(w);times.append(ms)
            ws.append(score_physical(r.h[44:45],w[None],r.weights,r.noise_w)[1][0])
            print("propagator/mixed B1",seed,r.map_id,r.route_id,flush=True)
        cpu=psutil.cpu_percent();ext=[v-others.get(k,v) for k,v in python_cpu_times().items()]
        ids,beams,times=np.array(ids),np.array(beams),np.array(times)
        rec=dict(**percentiles(times),seed=seed,method="propagator/scenarios-mixed",protocol="mobile-d2d-sync-variable-history-v1",
            scope="Host history copy to synchronized physical host beam; includes 230M forward, 196, coordinate/continuous anchors, fitted propagator, shape50, 402 alternatives and 54-beam final rank.",
            sample="All eight registered development maps, both routes, fixed frame 44, one request at a time.",
            cold_model_setup_s=setup,cold_first_call_ms=first,cold_setup_plus_first_s=setup+first/1000,process_start_to_first_beam_s=startup,
            warmup_ms=warm,hardware_before=hw,hardware_after=hardware(),mean_system_cpu_percent=cpu,
            other_persistent_python_jobs_using_cpu=sum(v>.25 for v in ext),other_persistent_python_cpu_seconds=float(sum(max(0,v) for v in ext)),
            source_sha256=file_digest(Path(__file__)),gold_sha256=file_digest(gold),
            route_stats={str(k):percentiles(times[ids[:,1]==k]) for k in (0,1)},
            batch_one_archive_comparison=comparison(beams,ref[idx],ws,scores[idx]),
            max_tx_power_error_w=float(np.max(abs((abs(beams)**2).sum(-1)-TX_POWER))))
        save_npz(output/"timing.npz",ids=ids,beam=beams,latency_ms=times,wsr=ws,archived_wsr=scores[idx])
        write_json(output/"timing.json",rec);print("propagator latency",seed,percentiles(times),flush=True)
    r=routes[0];raw=original_batches(model,r)
    actual=score_physical(r.h[r.frames],raw,r.weights,r.noise_w)[1]
    loc=[lookup[(r.map_id,r.route_id,f)] for f in r.frames]
    rec=comparison(raw,ref[loc],actual,scores[loc])
    rec.update(seed=seed,gold_sha256=file_digest(gold),matched_original_batch_boundaries=True)
    save_npz(output/"replay-first-route.npz",ids=keys[loc],beam=raw,wsr=actual,archived_wsr=scores[loc])
    write_json(output/"replay-first-route.json",rec);print("propagator archive",seed,rec,flush=True)
    if rec["max_projector_error"]>1e-4 or rec["max_abs_wsr_error"]>1e-4:
        raise ValueError("Propagator archive identity unavailable")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,required=True,choices=(0,1,2))
    cli.add_argument("--check-only",action="store_true")
    args=cli.parse_args();run(args.seed,args.check_only)
