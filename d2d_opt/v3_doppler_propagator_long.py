"""Continue a single winner of frozen, dual-axis corrected empirical WMMSE on the development set."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.data import load_routes
from .portfolio import ConditionalObjective
from .propagator_solve import CTRL, OUT as PROPAGATOR


OUT = PROPAGATOR / 'long'


def read(path):
    return json.loads(path.read_bytes())


def extend(job):
    path, contract, steps, cases, weights, source, expected = job
    if path.exists():
        with np.load(path) as data:
            if data['contract'].item() != contract:
                raise ValueError('Checkpoint contract differs')
        return str(path)
    started = perf_counter()
    mean = cases.mean(1)
    residual = cases-mean[:,None]
    cov = np.einsum('bsrti,bsrtj->brtij',residual.conj(),residual,optimize=True)/cases.shape[1]
    obj = ConditionalObjective(mean,cov,weights,cases.shape[1],samples=cases)
    start = source[:,None]/np.sqrt(TX_POWER)
    initial = obj.evaluate(start,False)[:,0]
    if expected is not None:
        np.testing.assert_allclose(initial,expected,rtol=2e-10,atol=1e-8)
    _, beam, value = next(obj.trajectories(start,[steps]))
    if (value < initial-1e-8).any():
        raise ValueError('Posterior WSR decreased')
    save_npz(path,contract=contract,beam=beam,conditional=value,initial=initial,elapsed=perf_counter()-started)
    return str(path)


def run(seed, marks, workers):
    folder = OUT/f'seed-{seed}'
    chunks = folder/'chunks'
    chunks.mkdir(parents=True,exist_ok=True)
    parent = PROPAGATOR if seed == 0 else PROPAGATOR/f'seed-{seed}'
    ctrl = CTRL.parent/f'seed-{seed}'
    prepared = perf_counter()
    archived = read(parent/'dev-wmmse.json')
    receipt = read(ctrl/'posterior.json')
    arrays = ctrl/'posterior.npz'
    if file_digest(arrays) != receipt['sha256'] or archived['baseline_posterior_sha256'] != receipt['sha256']:
        raise ValueError('Original frozen innovations changed')
    selected = read(PROPAGATOR/'fit.json')['selected']
    if archived['selected'] != selected:
        raise ValueError('Trained correction differs')
    files = [arrays, parent/'dev-centers.npz', parent/'dev-wmmse.npz', parent/'dev-wmmse.json',
             PROPAGATOR/'fit.npz', PROPAGATOR/'fit.json', Path(__file__), ROOT/'d2d_opt/propagator_solve.py',
             ROOT/'d2d_opt/portfolio.py', ROOT/'d2d_opt/v3_doppler_control.py', ROOT/'d2d_history/baseline_solver.py',
             ROOT/'d2d_beamforming/metrics.py']
    hashes = {p.relative_to(ROOT).as_posix():file_digest(p) for p in files}
    for name in ('d2d_opt/portfolio.py','d2d_history/baseline_solver.py','d2d_beamforming/metrics.py'):
        if hashes[name] != receipt['inputs_sha256'][name]:
            raise ValueError(f'Solver changed: {name}')
    if hashes['d2d_opt/v3_doppler_control.py'] != archived['solver_sha256']:
        raise ValueError('Prior solving implementation changed')
    with np.load(arrays) as data:
        ids, old, weights = (data[k] for k in ('ids','samples','weights'))
    with np.load(parent/'dev-centers.npz') as data:
        np.testing.assert_array_equal(ids,data['ids'])
        delta = data[selected]-data['base']
    cases = old+delta[:,None]
    del old
    if cases.shape != (624,64,8,8,4):
        raise ValueError('Expected 624 frames of 64 joint samples')
    draws_sha256 = hashlib.sha256(np.ascontiguousarray(cases).view(np.uint8)).hexdigest()
    routes = load_routes('dev')
    np.testing.assert_array_equal(ids,[(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    truth = np.concatenate([r.h[r.frames] for r in routes])
    wt = np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise = np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    summary_path = folder/'summary.json'
    if summary_path.exists():
        summary = read(summary_path)
        if summary['hashes'] != hashes or summary['draws_sha256'] != draws_sha256:
            raise ValueError('Saved receipt uses another source or posterior')
    else:
        summary = dict(seed=seed,split='dev',frames=len(ids),draws=64,selected=selected,hashes=hashes,
            draws_sha256=draws_sha256,corrected='cases = old + (centers[selected]-centers[base])[:,None]',
            initial_preparation_seconds=perf_counter()-prepared,workers=workers,scores={},costs={},convergence={},output_sha256={})
    for mark in marks:
        t = perf_counter()
        prior = 256 if mark == 1024 else mark//2
        source = parent/'dev-wmmse.npz' if prior==256 else folder/f'{prior}.npz'
        with np.load(source) as data:
            np.testing.assert_array_equal(ids,np.stack([data[k] for k in ('map_id','route','frame')],-1))
            previous = data['empirical256_beam' if prior==256 else 'beam']
            expected = None if prior==256 else data['conditional']
            reference_wsr = data['empirical256_wsr' if prior==256 else 'wsr']
        prior_real = score_physical(truth,previous,wt,noise)[1]
        np.testing.assert_allclose(prior_real,reference_wsr,rtol=1e-10,atol=2e-6)
        contract = json.dumps(dict(seed=seed,mark=mark,from_mark=prior,draws=draws_sha256,
            inputs=hashes,source_beam=file_digest(source)),sort_keys=True)
        jobs = []
        for i in range(0,len(ids),12):
            sl = slice(i,i+12)
            jobs.append((chunks/f'{mark}-{i:04d}.npz',contract,mark-prior,cases[sl],weights[sl],previous[sl],
                         None if expected is None else expected[sl]))
        fresh = sum(not j[0].exists() for j in jobs)
        with ProcessPoolExecutor(workers) as pool:
            paths=[]
            for i,path in enumerate(pool.map(extend,jobs),1):
                paths.append(path)
                if i%26==0:
                    print(seed,mark,i*12,flush=True)
        chunks_by_key = {k:[] for k in ('beam','conditional','initial','elapsed')}
        for path in paths:
            with np.load(path) as data:
                for k,a in chunks_by_key.items():
                    a.append(data[k])
        beam,value,initial = (np.concatenate(chunks_by_key[k]) for k in ('beam','conditional','initial'))
        change=value-initial
        real=score_physical(truth,beam,wt,noise)[1]
        if prior==256:
            save_npz(folder/'256.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=previous,wsr=prior_real,conditional=initial)
            summary['scores']['256']=aggregate(ids[:,0],ids[:,1],prior_real)
            summary['output_sha256']['256']=file_digest(folder/'256.npz')
        output=folder/f'{mark}.npz'
        save_npz(output,map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=beam,wsr=real,conditional=value)
        summary['scores'][str(mark)]=aggregate(ids[:,0],ids[:,1],real)
        summary['output_sha256'][str(mark)]=file_digest(output)
        summary['costs'][str(mark)]=dict(wall_seconds=perf_counter()-t,worker_seconds=float(np.sum(chunks_by_key['elapsed'])),fresh_batches=fresh)
        summary['convergence'][str(mark)]=dict(from_mark=prior,mean_conditional_gain=float(change.mean()),
            max_conditional_gain=float(change.max()),min_conditional_gain=float(change.min()),
            restart_error=None if expected is None else float(np.abs(expected-initial).max()))
        write_json(summary_path,summary)
        print(seed,mark,summary['scores'][str(mark)]['mean_wsr_bit_s_hz'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',required=True,type=int,choices=(0,1,2))
    p.add_argument('--budgets',type=int,nargs='+',choices=(1024,2048,4096),default=[1024,2048])
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    run(args.seed,args.budgets,args.workers)
