"""Compare frozen motion posteriors with a common, strictly causal high-budget empirical WMMSE."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .portfolio import ConditionalObjective,top_candidates
from .propagator_solve import CTRL,OUT as PRIOR
from .v4_motion_study import OUT

CASES=('base','local','shared','shared-applied-shuffled','shuffled')


def worker(job):
    path,samples,w,starts,steps,contract=job
    if path.exists():
        with np.load(path) as data:
            if data['contract'].item()!=contract:raise ValueError('Changed inputs, outputs must be in a fresh directory')
        return str(path)
    t=perf_counter();mean=samples.mean(1);e=samples-mean[:,None]
    cov=np.einsum('bsrti,bsrtj->brtij',e.conj(),e,optimize=True)/samples.shape[1]
    obj=ConditionalObjective(mean,cov,w,64,samples=samples);power=np.sqrt(TX_POWER)
    scores=obj.evaluate(starts/power,False);idx=np.argsort(-scores,axis=1,kind='stable')[:,:2]
    chosen=starts[np.arange(len(w))[:,None],idx]/power
    results={};at=np.arange(len(w))
    for mark,beam,conditional in obj.trajectories(chosen,[0,64,256],all_starts=True):
        winner=conditional.argmax(1);results[f'b{mark}']=beam[at,winner];results[f'c{mark}']=conditional[at,winner]
    if steps>256:
        _,beam,conditional=next(obj.trajectories(results['b256'][:,None]/power,[steps-256]))
        results[f'b{steps}']=beam;results[f'c{steps}']=conditional
    save_npz(path,contract=contract,selected_start=idx,seconds=perf_counter()-t,**results)
    return str(path)


def run(seed,case,workers,steps):
    folder=OUT/f'seed-{seed}';out=folder/'wmmse'/case;out.mkdir(parents=True,exist_ok=True)
    ck=folder/'dev-centers.npz';base=CTRL.parent/f'seed-{seed}';p=PRIOR if seed==0 else PRIOR/f'seed-{seed}'
    t=perf_counter();training=json.loads((PRIOR/'fit.json').read_bytes())
    with np.load(base/'posterior.npz') as data:ids,wt,old=(data[k] for k in ('ids','weights','samples'))
    with np.load(p/'dev-centers.npz') as data:
        np.testing.assert_array_equal(ids,data['ids']);change=data[training['selected']]-data['base']
    with np.load(ck) as data:
        np.testing.assert_array_equal(ids,data['ids']);extra=data[case]-data['base']
    samples=old+change[:,None]+extra[:,None];del old
    upstream=ROOT/'results/optimization-v3'
    paths=[(PRIOR/f'long/seed-{seed}/4096.npz','beam'),
           (p/'dev-scenarios-corrected.npz','mixed_beam'),(p/'dev-scenarios-corrected.npz','empirical_beam'),
           (p/'dev-scenarios-corrected.npz','calibrated_beam'),(upstream/f'beam-blend/seed-{seed}/learned-polished.npz','beam'),
           (upstream/f'beam-blend/seed-{seed}/matched-wmmse.npz','beam'),(p/'dev-wmmse.npz','empirical256_beam')]
    anchors=[];hashes={}
    for file,k in paths:
        with np.load(file) as data:
            keys=data['ids'] if 'ids' in data.files else np.stack([data[j] for j in ('map_id','route','frame')],axis=1)
            np.testing.assert_array_equal(ids,keys);anchors.append(data[k])
        hashes[file.relative_to(ROOT).as_posix()]=file_digest(file)
    for file in (ck,p/'dev-centers.npz',base/'posterior.npz',Path(__file__),ROOT/'d2d_opt/portfolio.py',ROOT/'d2d_history/baseline_solver.py'):
        hashes[file.relative_to(ROOT).as_posix()]=file_digest(file)
    contract=json.dumps(dict(case=case,seed=seed,steps=steps,hashes=hashes),sort_keys=True)
    anchors=np.stack(anchors,axis=1);jobs=[]
    for i in range(0,len(ids),12):
        sl=slice(i,i+12);jobs.append((out/f'chunk-{steps}-{i:04d}.npz',samples[sl],wt[sl],anchors[sl],steps,contract))
    with ProcessPoolExecutor(workers) as pool:
        finished=[]
        for i,path in enumerate(pool.map(worker,jobs),1):
            finished.append(path)
            if i%26==0:print(seed,case,i*12,flush=True)
    marks=[0,64,256]+([steps] if steps>256 else []);collection={k:[] for m in marks for k in (f'b{m}',f'c{m}')};work=0
    for path in finished:
        with np.load(path) as data:
            for k in collection:collection[k].append(data[k])
            work+=data['seconds'].item()
    r=load_routes('dev');np.testing.assert_array_equal(ids,[(x.map_id,x.route_id,f) for x in r for f in x.frames]);actual=np.concatenate([x.h[x.frames] for x in r]);weights=np.concatenate([np.tile(x.weights,(len(x.frames),1)) for x in r]);noise=np.concatenate([np.full(len(x.frames),x.noise_w) for x in r]);scores={};condition={}
    for m in marks:
        beam=np.concatenate(collection[f'b{m}']);cs=np.concatenate(collection[f'c{m}']);real=score_physical(actual,beam,weights,noise)[1]
        scores[m]=aggregate(ids[:,0],ids[:,1],real);condition[m]=aggregate(ids[:,0],ids[:,1],cs)
        save_npz(out/f'{m}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=beam,conditional=cs,wsr=real)
    write_json(out/'summary.json',dict(seed=seed,case=case,workers=workers,steps=steps,initial=7,continue_starts=2,
        steps_256_follow_winner=True,draws=64,scores=scores,conditional=condition,work_seconds=work,wall_seconds=perf_counter()-t,
        files=hashes,method='Same seven frozen causal initializations for every posterior; choose two with all 64 draws, run both to 256, extend conditional winner up to the final budget.'))
    print(seed,case,{m:scores[m]['mean_wsr_bit_s_hz'] for m in marks},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(0,1,2),required=True);p.add_argument('--cases',nargs='+',choices=CASES,default=CASES);p.add_argument('--workers',type=int,default=2);p.add_argument('--steps',type=int,choices=(256,1024),default=1024);a=p.parse_args()
    for case in a.cases:run(a.seed,case,a.workers,a.steps)
