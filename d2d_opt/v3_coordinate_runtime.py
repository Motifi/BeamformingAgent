"""Raw K24 -> locked 230M hidden state -> 196 beams -> expanded-0.5 coordinate policy."""
from time import perf_counter
_IMPORT_START = perf_counter()
import os
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import batch, save_npz, write_json
from d2d_history.data import history, load_routes
from .confirmation_engine import Method
from .v3_coordinate_field import CAL, SQRT_P, TX, CalibratedRate, evaluate_bank, local_search
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_mixed_solver import solve_candidates
from .v3_spatial_eval import BASE, candidate_inputs, make_decisions, score_set
from .v3_spatial_modes import phase_align, predict_modes


OUT = ROOT/"results/optimization-v3/runtime"
COORD = OUT.parent/"coordinate-field"
SAMPLE = (25,44,63)


class CoordinatePolicy:
    """Causal callable. Its only live inputs are complex CSI, receiver weights, and receiver noise."""
    def __init__(self, seed):
        self.seed = seed
        lock = json.loads((BASE/"confirmation/lock.json").read_bytes())
        self.spec = lock["spec"]["method"]
        self.hidden = Method(self.spec,seed)
        self.joint = JointDirections(seed)
        self.field_file = CAL/f"s8-t512/seed-{seed}/model.pt"
        checkpoint = torch.load(self.field_file,map_location="cpu",weights_only=True)
        self.field = CalibratedRate(checkpoint["channels"]).eval()
        self.field.load_state_dict(checkpoint["parameters"])

    def decode_and_anchor(self, observation, weights, noise):
        x,mu,cov,wt = self.hidden.read_hidden(observation,weights,noise)
        pool,choices,_ = make_decisions(x,mu,cov,wt,self.hidden.ranker)
        pos = np.arange(len(x))
        anchors = np.stack([pool[pos,choices["original"]],pool[pos,choices["only_new"]]],axis=1)
        return x,mu,cov,wt,anchors

    def bank(self, x,mu,cov,weights,anchors,noise):
        point,err = self.joint.posterior(x, noise_w=noise, normalized=True)
        gain = np.sqrt(TX_POWER/noise)
        point,err = point*gain,err*gain
        pool,ranking,_ = solve_candidates(x,point,err,mu,cov,weights,anchors,self.hidden.ranker)
        if pool.shape[1] != 196:
            raise ValueError("Unexpected mixed search bank")
        return pool,ranking["mixed_rank"],point,err

    def coordinates(self,x,cov,weights,point,err,bank,existing):
        spatial = phase_align(predict_modes(x),point)
        mid = .5*(spatial+point)
        initial,powers = evaluate_bank(self.field,x,mid,err,weights,bank,return_power=True)
        raw = abs(np.einsum("bsrtp,bctp->bcsrt",mid[:,None]+err[:,3::4],bank/SQRT_P,optimize=True))**2
        generated = []
        for i in range(len(x)):
            starts = np.r_[existing[i].argmax(),np.argsort(-.5*(existing[i]+initial[i]),kind="stable")[:3]]
            a = local_search(powers[i],weights[i],starts)
            b = local_search(raw[i],weights[i],starts)
            generated.append(bank[i,np.concatenate([a,b]),TX[None,:]])
        new = np.stack(generated)
        empirical = objective(point[:,None]+err[:,1::2],weights)[0].evaluate(new/SQRT_P,False)
        blended = objective(mid[:,None]+err[:,1::2],weights)[0].evaluate(new/SQRT_P,False)
        data = candidate_inputs(x,new)
        spectral = score_set(data,spatial,cov.astype(complex),weights,self.hidden.ranker)
        base = score_set(data,point,cov.astype(complex),weights,self.hidden.ranker)
        prior = (empirical+blended+spectral+base)/4
        calibrated = evaluate_bank(self.field,x,mid,err,weights,new)
        combined = np.concatenate([bank,new],axis=1)
        if combined.shape[1] != 332: raise ValueError("Unexpected coordinate bank")
        score = .5*np.concatenate([existing,prior],axis=1)+.5*np.concatenate([initial,calibrated],axis=1)
        choice = score.argmax(1)
        return np.ascontiguousarray(combined[np.arange(len(x)),choice]), choice

    @torch.inference_mode()
    def __call__(self, observation,weights,noise):
        x,mu,cov,wt,anchors = self.decode_and_anchor(observation,weights,noise)
        bank,existing,point,err = self.bank(x,mu,cov,wt,anchors,noise)
        return self.coordinates(x,cov,wt,point,err,bank,existing)[0]


def replay_original_batches(policy,r):
    """Rebuild each stage on the original evaluation batch boundaries for finite-precision identity."""
    raw=[]
    for fs in np.array_split(r.frames,5):
        wt = np.broadcast_to(r.weights,(len(fs),8)).copy()
        raw.append(policy.decode_and_anchor(batch(r,24,fs),wt,r.noise_w))
    x,mu,cov,wt,anchors = (np.concatenate(z) for z in zip(*raw,strict=True))
    mixed=[]
    for ix in np.array_split(np.arange(len(x)),6):
        mixed.append(policy.bank(x[ix],mu[ix],cov[ix],wt[ix],anchors[ix],r.noise_w))
    bank,prior,p,e = (np.concatenate(z) for z in zip(*mixed,strict=True))
    out=[]
    for ix in np.array_split(np.arange(len(x)),13):
        out.append(policy.coordinates(x[ix],cov[ix],wt[ix],p[ix],e[ix],bank[ix],prior[ix])[0])
    return np.concatenate(out)


def hardware():
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    query = ["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu","--format=csv,noheader"]
    gpu = subprocess.run(query,capture_output=True,text=True,check=True).stdout.strip()
    return dict(cpu=cpu,physical_cores=psutil.cpu_count(logical=False),logical_cores=psutil.cpu_count(),
                gpu_status=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,torch_threads=torch.get_num_threads(),
                numpy=np.__version__,os=platform.platform(),free_memory_gib=psutil.virtual_memory().available/2**30)


def python_cpu_times():
    result={}
    for p in psutil.process_iter(["pid","name","cpu_times"],ad_value=None):
        info=p.info;name=(info["name"] or "").lower();c=info["cpu_times"]
        if "python" in name and c is not None and info["pid"]!=os.getpid():
            result[info["pid"]]=c.user+c.system
    return result


def percentiles(ms):
    values=np.asarray(ms)
    p=np.percentile(values,[50,95,99])
    return dict(calls=len(values),p50_ms=float(p[0]),p95_ms=float(p[1]),p99_ms=float(p[2]),
                minimum_ms=float(values.min()),maximum_ms=float(values.max()),
                on_time_calls=int((values<=12).sum()),on_time_rate=float((values<=12).mean()))


def comparison(w,old,score,old_scores):
    projector = lambda b:b[..., :,None]*b[...,None,:].conj()/TX_POWER
    delta = np.max(abs(projector(w)-projector(old)),axis=(-3,-2,-1))
    err=np.asarray(score)-np.asarray(old_scores)
    return dict(calls=len(w),exact_physical_decisions=int(np.all(w==old,axis=(-1,-2)).sum()),
                equivalent_projectors_at_1e_5=int((delta<1e-5).sum()),
                max_projector_error=float(delta.max()),max_abs_wsr_error=float(abs(err).max()),
                mean_abs_wsr_error=float(abs(err).mean()),mean_signed_wsr_error=float(err.mean()))


def run(seed,audit):
    torch.set_num_threads(2)
    folder=OUT/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    routes=load_routes("dev")
    gold_path=COORD/f"seed-{seed}/expanded-0.5.npz"
    with np.load(gold_path,allow_pickle=False) as gold:
        ids=np.column_stack([gold[k] for k in ("map_id","route","frame")])
        old=gold["beam"];scores=gold["wsr"]
    location={tuple(k):i for i,k in enumerate(ids)}
    if len(location)!=624 or len({r.map_id for r in routes})!=8:raise ValueError("Wrong development panel")
    start=perf_counter()
    model=CoordinatePolicy(seed)
    torch.cuda.synchronize()
    load_seconds=perf_counter()-start
    def send(r,f):
        torch.cuda.synchronize()
        before=perf_counter()
        w=model(history(r.h,int(f),24)[None],r.weights[None],r.noise_w)[0]
        torch.cuda.synchronize()
        return w,1000*(perf_counter()-before)
    first=routes[0]
    _,cold_ms=send(first,26)
    cold_wall=perf_counter()-_IMPORT_START
    warmups=[send(first,f)[1] for f in (27,28)]
    hw=hardware();others=python_cpu_times();psutil.cpu_percent()
    keys=[];buffers=[];times=[];rates=[];idx=[]
    for r in routes:
        for f in SAMPLE:
            w,ms=send(r,f)
            key=(r.map_id,r.route_id,f)
            i=location[key]
            actual=score_physical(r.h[f:f+1],w[None],r.weights,r.noise_w)[1][0]
            keys.append(key);buffers.append(w);times.append(ms);rates.append(actual);idx.append(i)
        print("batch 1",seed,r.map_id,r.route_id,len(times),flush=True)
    cpu_use=psutil.cpu_percent()
    after=python_cpu_times()
    external=[v-others.get(k,v) for k,v in after.items()]
    keys=np.asarray(keys);buffers=np.asarray(buffers);times=np.asarray(times);rates=np.asarray(rates)
    stats=percentiles(times)
    stats.update(seed=seed,protocol="mobile-d2d-sync-variable-history-v1",method="coordinate-field/expanded-0.5",
                 source_sha256=file_digest(Path(__file__)),gold_sha256=file_digest(gold_path),
                 field_sha256=file_digest(model.field_file),checkpoint_sha256=file_digest(ROOT/model.spec["model_folder"]/f"seed-{seed}/checkpoint.pt"),
                 ranker_sha256=file_digest(ROOT/model.spec["rank_folder"]/f"seed-{seed}/ranker.pt"),
                 direction_sha256=file_digest(OUT.parent/f"directions/seed-{seed}/net.pt"),
                 scope="Fresh chronological CPU K24 complex copy, 230M CUDA hidden forward, CPU anchors, 196-beam pool, coordinate expansions to 332, physical CPU beam ready and synchronized. Post-hoc scoring is outside timing.",
                 sample="All 8 dev maps, both registered routes, fixed frames [25,44,63]. All 8 development geometries have random-buildings hashes.",
                 cold_model_setup_s=load_seconds,cold_first_call_ms=cold_ms,cold_setup_plus_first_s=load_seconds+cold_ms/1000,
                 process_start_to_first_beam_s=cold_wall,warmup_ms=warmups,hardware_before=hw,hardware_after=hardware(),
                 mean_system_cpu_percent=cpu_use,other_persistent_python_jobs_using_cpu=sum(v>.25 for v in external),
                 other_persistent_python_cpu_seconds=float(sum(max(0,v) for v in external)),
                 route_stats={str(route):percentiles(times[keys[:,1]==route]) for route in (0,1)},
                 batch_one_archive_comparison=comparison(buffers,old[idx],rates,scores[idx]),
                 max_tx_power_error_w=float(np.max(abs((abs(buffers)**2).sum(-1)-TX_POWER))))
    save_npz(folder/"timing.npz",ids=keys,beam=buffers,latency_ms=times,wsr=rates,archived_wsr=scores[idx])
    write_json(folder/"timing.json",stats)
    print("timing",seed,percentiles(times),stats["batch_one_archive_comparison"],flush=True)
    selected=routes if audit=="full" else routes[:1]
    actual=[];aud_ids=[];archive_idx=[];beams=[]
    for r in selected:
        w=replay_original_batches(model,r)
        actual.extend(score_physical(r.h[r.frames],w,r.weights,r.noise_w)[1]);beams.append(w)
        for f in r.frames:
            key=(r.map_id,r.route_id,int(f));aud_ids.append(key);archive_idx.append(location[key])
        print("archive replay",seed,r.map_id,r.route_id,flush=True)
    raw=np.concatenate(beams)
    record=comparison(raw,old[archive_idx],actual,scores[archive_idx])
    record.update(gold_sha256=file_digest(gold_path),method=stats["method"],seed=seed,matched_original_batch_boundaries=True)
    save_npz(folder/f"replay-{audit}.npz",ids=aud_ids,beam=raw,wsr=actual,archived_wsr=scores[archive_idx])
    write_json(folder/f"replay-{audit}.json",record)
    print("archive",seed,record,flush=True)
    if record["max_projector_error"]>1e-4 or record["max_abs_wsr_error"]>1e-4:
        raise ValueError("Original-batch replay failed archive identity check")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    cli.add_argument("--audit",choices=("first-route","full"),default="first-route")
    a=cli.parse_args();run(a.seed,a.audit)
