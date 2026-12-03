"""End-to-end physical replay and batch-one delivery of the 402-beam scenarios/mixed policy."""
from time import perf_counter
START = perf_counter()
from .v3_coordinate_runtime import (CoordinatePolicy,CAL,OUT,SQRT_P,TX_POWER,comparison,hardware,
                                    percentiles,python_cpu_times,score_physical)
import argparse
import os
from pathlib import Path
import numpy as np
import psutil
import torch
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import batch,save_npz,write_json
from d2d_history.data import history,load_routes
from .v3_continuous import field,update
from .v3_coordinate_field import evaluate_bank
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_doppler_api import DopplerPoint
from .v3_joint_calibration import CalibratedRate
from .v3_local_risk_api import recolor_innovations
from .v3_scenarios import scenarios
from .v3_spatial_eval import candidate_inputs,make_decisions,score_set
from .v3_spatial_modes import phase_align,predict_modes


class ScenarioPolicy(CoordinatePolicy):
    def __init__(self,seed,*,decoder=None):
        """Inject a seed-matched .read_hidden(raw,weights,noise) and .ranker for matched ablations."""
        if decoder is None:
            super().__init__(seed)
        else:
            self.seed,self.hidden=seed,decoder
            self.joint=JointDirections(seed)
            self.field_file=CAL/f"s8-t512/seed-{seed}/model.pt"
            checkpoint=torch.load(self.field_file,map_location="cpu",weights_only=True)
            self.field=CalibratedRate(checkpoint["channels"]).eval()
            self.field.load_state_dict(checkpoint["parameters"])
        self.doppler=DopplerPoint(seed)

    def anchors_from_hidden(self,x,mu,cov,weights):
        pool,choices,_=make_decisions(x,mu,cov,weights,self.hidden.ranker)
        row=np.arange(len(x))
        return np.stack([pool[row,choices["original"]],pool[row,choices["only_new"]]],axis=1)

    def decode_and_anchor(self,observation,weights,noise):
        x,mu,cov,wt=self.hidden.read_hidden(observation,weights,noise)
        return x,mu,cov,wt,self.anchors_from_hidden(x,mu,cov,wt)

    def continuous(self,x,cov,wt,point,err,bank,prior):
        # The continuous-head archive retained the decoder's original complex64 covariance.
        cov=cov.astype(np.complex64,copy=False)
        spatial=phase_align(predict_modes(x),point);mid=.5*(spatial+point)
        positions=np.argsort(-prior,axis=-1,kind="stable")[:,[0,1,3,7,15]]
        initial=bank[np.arange(len(x))[:,None],positions]/SQRT_P
        branches=[initial]
        for fraction in (0.,.5,1.):
            w=initial.copy()
            for k in range(6):
                if k in (0,2,4):
                    shift,stretch=field(self.field,x,mid,err,wt,w)
                    shift*=fraction
                    stretch=1+fraction*(stretch-1)
                w=update(mid[:,None]+err[:,1::4],wt,w,shift,stretch)
                if k in (0,2,5):branches.append(w)
        extra=np.concatenate(branches,axis=1)*SQRT_P
        context=candidate_inputs(x,extra)
        raw=objective(point[:,None]+err[:,1::2],wt)[0].evaluate(extra/SQRT_P,False)
        middle=objective(mid[:,None]+err[:,1::2],wt)[0].evaluate(extra/SQRT_P,False)
        rank=.25*(raw+middle+score_set(context,point,cov,wt,self.hidden.ranker)
                  +score_set(context,spatial,cov,wt,self.hidden.ranker))
        calibration=evaluate_bank(self.field,x,mid,err,wt,extra)
        return extra[np.arange(len(x)),(.5*rank+.5*calibration).argmax(1)]

    def scenario_beam(self,x,wt,original,err,bank,anchors,noise):
        dop=phase_align(self.doppler(x,noise_w=noise,normalized=True)*np.sqrt(TX_POWER/noise),original)
        spatial=phase_align(predict_modes(x),original)
        mid=.5*dop+.25*(original+spatial)
        local=recolor_innovations(x,mid,err,history_normalized=True,posterior_normalized=True)
        new=scenarios([mid,dop,spatial],local,wt,anchors)
        unrefined=np.concatenate([anchors,bank,new],axis=1)
        opt,_,cov=objective(mid[:,None]+local[:,1::2],wt)
        alt=objective(original[:,None]+err[:,1::2],wt)[0]
        raw=opt.evaluate(unrefined/SQRT_P,False)
        ref=alt.evaluate(unrefined/SQRT_P,False)
        pos=np.arange(len(x))[:,None]
        first=np.argsort(-(.75*raw+.25*ref),axis=1,kind="stable")[:,:12]
        polish=next(opt.trajectories(unrefined[pos,first]/SQRT_P,[32],all_starts=True))[1]
        keep=np.concatenate([np.tile(np.arange(2),(len(x),1)),np.argsort(-raw,axis=1)[:,:20],
                             np.argsort(-ref,axis=1)[:,:20]],axis=1)
        pool=np.concatenate([unrefined[pos,keep],polish],axis=1)
        if unrefined.shape[1]+polish.shape[1]!=402 or pool.shape[1]!=54:
            raise ValueError("Unexpected scenario bank or shortlist")
        empirical=opt.evaluate(pool/SQRT_P,False)
        ordinary=alt.evaluate(pool/SQRT_P,False)
        rank=score_set(candidate_inputs(x,pool),mid,cov,wt,self.hidden.ranker)
        calibration=evaluate_bank(self.field,x,mid,local,wt,pool)
        choose=(.25*(empirical+ordinary+rank+calibration)).argmax(1)
        return np.ascontiguousarray(pool[np.arange(len(x)),choose])

    @torch.inference_mode()
    def __call__(self,observation,weights,noise):
        x,mu,cov,wt,anchors=self.decode_and_anchor(observation,weights,noise)
        bank,rank,point,err=self.bank(x,mu,cov,wt,anchors,noise)
        c=self.coordinates(x,cov,wt,point,err,bank,rank)[0]
        u=self.continuous(x,cov,wt,point,err,bank,rank)
        return self.scenario_beam(x,wt,point,err,bank,np.stack([c,u],axis=1),noise)


def replay(policy,r):
    def parts(n):return np.array_split(np.arange(len(r.frames)),n)
    history_data=[]
    for ix in parts(5):
        wt=np.broadcast_to(r.weights,(len(ix),8)).copy()
        history_data.append(policy.decode_and_anchor(batch(r,24,r.frames[ix]),wt,r.noise_w))
    x,mu,cov,wt,anchors=(np.concatenate(z) for z in zip(*history_data,strict=True))
    rows=[policy.bank(x[ix],mu[ix],cov[ix],wt[ix],anchors[ix],r.noise_w) for ix in parts(6)]
    bank,old,_,_=(np.concatenate(z) for z in zip(*rows,strict=True))
    def joint(ix):
        # The CPU point network's finite-precision GEMM also depends on batch width.
        point,err=policy.joint.posterior(x[ix],noise_w=r.noise_w,normalized=True)
        gain=np.sqrt(TX_POWER/r.noise_w)
        return point*gain,err*gain
    c=np.concatenate([policy.coordinates(x[ix],cov[ix],wt[ix],*joint(ix),bank[ix],old[ix])[0] for ix in parts(13)])
    u=np.concatenate([policy.continuous(x[ix],cov[ix],wt[ix],*joint(ix),bank[ix],old[ix]) for ix in parts(8)])
    both=np.stack([c,u],axis=1)
    return np.concatenate([policy.scenario_beam(x[ix],wt[ix],*joint(ix),bank[ix],both[ix],r.noise_w) for ix in parts(10)])


def run(seed):
    torch.set_num_threads(2)
    routes=load_routes("dev")
    folder=OUT/"scenarios"/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    gold=OUT.parent/f"scenarios/seed-{seed}/mixed.npz"
    with np.load(gold) as z:
        keys=np.column_stack([z[k] for k in ("map_id","route","frame")])
        ref=z["beam"];gold_wsr=z["wsr"]
    lookup={tuple(k):i for i,k in enumerate(keys)}
    t=perf_counter();policy=ScenarioPolicy(seed);torch.cuda.synchronize();setup=perf_counter()-t
    def deliver(r,f):
        torch.cuda.synchronize();since=perf_counter()
        w=policy(history(r.h,f,24)[None],r.weights[None],r.noise_w)[0]
        torch.cuda.synchronize()
        return w,1000*(perf_counter()-since)
    _,cold=deliver(routes[0],26)
    cold_wall=perf_counter()-START
    warm=[deliver(routes[0],f)[1] for f in (27,28)]
    hw=hardware();others=python_cpu_times();psutil.cpu_percent()
    ids=[];times=[];beams=[];scores=[];idx=[]
    for r in routes:
        f=44
        w,ms=deliver(r,f)
        actual=score_physical(r.h[f:f+1],w[None],r.weights,r.noise_w)[1][0]
        key=(r.map_id,r.route_id,f)
        ids.append(key);times.append(ms);beams.append(w);scores.append(actual);idx.append(lookup[key])
        print("scenarios B1",seed,r.map_id,r.route_id,flush=True)
    cpu=psutil.cpu_percent()
    others_end=python_cpu_times()
    ext=[v-others.get(k,v) for k,v in others_end.items()]
    ids,beams,times=np.array(ids),np.array(beams),np.array(times)
    stats=percentiles(times)
    report=dict(**stats,seed=seed,method="scenarios/mixed",protocol="mobile-d2d-sync-variable-history-v1",
         sample="Eight registered development maps, route 0 and 1, f=44 fixed before timing. Random-buildings only.",
         scope="Clock from fresh host K=24 complex CSI copy to synchronized host W, including both computed anchors, 196 mixed beams, 402 candidates and 54-entry ranking.",
         source_sha256=file_digest(Path(__file__)),coordinate_source_sha256=file_digest(Path(__file__).with_name("v3_coordinate_runtime.py")),
         gold_sha256=file_digest(gold),cold_model_setup_s=setup,cold_first_call_ms=cold,cold_setup_plus_first_s=setup+cold/1000,
         process_start_to_first_beam_s=cold_wall,warmup_ms=warm,hardware_before=hw,hardware_after=hardware(),
         mean_system_cpu_percent=cpu,other_persistent_python_jobs_using_cpu=sum(v>.25 for v in ext),
         other_persistent_python_cpu_seconds=float(sum(max(0,v) for v in ext)),
         route_stats={str(route):percentiles(times[ids[:,1]==route]) for route in (0,1)},
         batch_one_archive_comparison=comparison(beams,ref[idx],scores,gold_wsr[idx]),
         max_tx_power_error_w=float(np.max(abs((abs(beams)**2).sum(-1)-TX_POWER))))
    save_npz(folder/"timing.npz",ids=ids,beam=beams,latency_ms=times,wsr=scores,archived_wsr=gold_wsr[idx])
    write_json(folder/"timing.json",report)
    print("scenario latency",seed,stats,flush=True)
    r=routes[0];out=replay(policy,r)
    actual=score_physical(r.h[r.frames],out,r.weights,r.noise_w)[1]
    loc=[lookup[(r.map_id,r.route_id,f)] for f in r.frames]
    record=comparison(out,ref[loc],actual,gold_wsr[loc])
    record.update(seed=seed,gold_sha256=file_digest(gold),matched_original_batch_boundaries=True)
    save_npz(folder/"replay-first-route.npz",ids=keys[loc],beam=out,wsr=actual,archived_wsr=gold_wsr[loc])
    write_json(folder/"replay-first-route.json",record)
    print("scenario archive replay",seed,record,flush=True)
    if record["max_projector_error"]>1e-4 or record["max_abs_wsr_error"]>1e-4:
        raise ValueError("Original-batch replay differs from scenario archive")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    run(cli.parse_args().seed)
