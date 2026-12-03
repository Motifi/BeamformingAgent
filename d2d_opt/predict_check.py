"""Freeze and audit one causal posterior policy on its registered development frames."""
import argparse
import json
import platform
from time import perf_counter_ns

from .predict_study import (LARGE,OUT,PROTOCOL_ID,aggregate,batch,digest,load_routes,
                            predict,save_npz,solve_panel,write_json)
from .predict_risk import posterior
from d2d_history.baseline_predictor import conditional_covariance
from d2d_history.baseline_refine import CHECK, posterior_scores
from d2d_history.baseline_solver import solve
from d2d_beamforming.simulation import TX_POWER
from d2d_history.data import history
import numpy as np


def load_policy(folder):
    record = json.loads((folder/'summary.json').read_bytes())
    if record['protocol_id'] != PROTOCOL_ID or record['budget'] != LARGE:
        raise ValueError('Unrecognized frozen protocol or solver budget')
    with np.load(folder/'calibration.npz', allow_pickle=False) as arch:
        groups, inflation = arch['covariance'], float(arch['inflation'])
        transfer = (arch['coef'],float(arch['beta'])) if 'coef' in arch.files else None
    source = record.get('calibration_sha256')
    if source and digest(folder/'calibration.npz') != source:
        raise ValueError('Modified training calibration')
    if groups.shape[0] not in (10,60):
        raise ValueError('Unknown posterior parameterization')

    def policy(x, weights, noise):
        if x.shape != (record['k'],8,8,4) or not np.iscomplexobj(x):
            raise ValueError('Expected registered complete complex history oldest to newest')
        x = x[None]
        if transfer is not None:
            from .predict_transfer import design,correction
            mu,g,ramp,scale,features=design(x)
            coef,beta=transfer
            mu+=beta*correction(features,g,coef,ramp,scale)
            cov=groups[g]*ramp[..., :,None].conj()*ramp[..., None,:]*scale[...,None,None]**2
        elif len(groups) == 60:
            mu, cov = posterior(x, record['params'], groups)
        else:
            mu = predict(x, record['params'])
            cov = conditional_covariance(x, groups)
        norm = TX_POWER/noise
        return solve(mu * np.sqrt(norm), cov * (norm*inflation), weights[None], **LARGE)[0][0]
    return policy


def interface(folder, record, dev, frozen):
    k=record['k']
    r=dev[0]
    f=int(r.frames[len(r.frames)//2])
    x=history(r.h,f,k)
    np.testing.assert_array_equal(x,r.h[f-k:f])
    if x.shape!=(k,8,8,4) or not np.iscomplexobj(x):
        raise ValueError('Expected full raw row channels')
    # Future mutation is intentionally much larger than physical coefficients.
    poisoned=r.h.copy()
    poisoned[f:]=10+17j
    clean=frozen(x,r.weights,r.noise_w)
    intervention=frozen(history(poisoned,f,k),r.weights,r.noise_w)
    np.testing.assert_array_equal(clean,intervention)
    def project(w):
        return w[..., :,None] * w[...,None,:].conj()/TX_POWER
    def delta(xp):
        return float(np.max(abs(project(frozen(xp,r.weights,r.noise_w))-project(clean))))
    order_delta=delta(x[::-1].copy())
    oldest=x.copy()
    oldest[0]=0
    oldest_delta=delta(oldest)
    port_delta=[]
    for p in range(4):
        corrupt=x.copy()
        corrupt[...,p]=corrupt[...,p].real
        port_delta.append(delta(corrupt))
    summary=dict(protocol_id=PROTOCOL_ID,k=k,map=r.map_id,route=r.route_id,send_frame=f,decision_frame=f-1,
             axes=['oldest_to_newest','Rx','Tx','port'],complex_dtype=str(x.dtype),shape=list(x.shape),
             future_mutation_max_beam_difference=float(np.max(abs(clean-intervention))),
             reversed_time_projector_change=order_delta,zero_oldest_projector_change=oldest_delta,
             remove_imaginary_part_projector_change_by_port=port_delta,
             per_tx_power_w=(abs(clean)**2).sum(-1).tolist())
    np.testing.assert_allclose(summary['per_tx_power_w'],TX_POWER,rtol=1e-12,atol=0.)
    if min([order_delta,oldest_delta,*port_delta]) <= 1e-6:
        raise AssertionError('Probe did not distinguish one required input intervention')
    write_json(folder/'interface.json',summary)
    print(summary, flush=True)


def verify(folder, latency=False, stride=1, audit=False):
    record = json.loads((folder/'summary.json').read_bytes())
    dev = load_routes('dev')
    k = record['k']
    frozen = load_policy(folder)
    for name, key in [('dev-beams.npz','beam_sha256'), ('dev-posterior.npz','posterior_sha256')]:
        if digest(folder/name) != record[key]:
            raise ValueError(f'Frozen file changed: {name}')
    if audit:
        return interface(folder,record,dev,frozen)
    with np.load(folder/'dev-beams.npz') as raw:
        archive = {key:raw[key] for key in raw.files}
    if latency:
        timing, frames, maps, routes, beams = [], [], [], [], []
        for _ in range(3):
            frozen(batch(dev[0],k,[dev[0].frames[0]])[0],dev[0].weights,dev[0].noise_w)
        for r in dev:
            for f in r.frames[::stride]:
                start = perf_counter_ns()
                w = frozen(batch(r,k,[f])[0], r.weights, r.noise_w)
                timing.append((perf_counter_ns()-start) / 1e6)
                frames.append(f)
                maps.append(r.map_id)
                routes.append(r.route_id)
                beams.append(w)
        stored = dict(zip(zip(archive['map_id'], archive['route'], archive['frame']),archive['beam'],strict=True))
        compare = np.stack([stored[key] for key in zip(maps,routes,frames,strict=True)])
        a, b = np.stack(beams), compare
        project = lambda x: x[..., :,None] * x[..., None,:].conj() / TX_POWER
        summary = dict(protocol_id=PROTOCOL_ID, frames=len(timing), stride=stride, batch=1, warmup=3,
                  cpu=platform.processor(), timing='CSI history packing through physical beam on CPU',
                  max_relative_tx_power_error=float(np.max(abs((abs(a)**2).sum(-1)/TX_POWER-1))),
                  max_projector_delta_vs_batched=float(np.max(abs(project(a)-project(b)))),
                  p50=float(np.percentile(timing,50)),p95=float(np.percentile(timing,95)),
                  p99=float(np.percentile(timing,99)), on_time_12ms=float(np.mean(np.array(timing) <= 12)))
        save_npz(folder/f'latency-stride{stride}.npz',ms=timing,frame=frames,map_id=maps,route=routes,beam=a)
        write_json(folder/f'latency-stride{stride}.json', summary)
        print(summary, flush=True)
        return
    with np.load(folder/'dev-posterior.npz',allow_pickle=False) as raw:
        data = {key:raw[key] for key in raw.files if key!='protocol_id'}
    for key in ('map_id','route','frame'):
        np.testing.assert_array_equal(data[key], archive[key])
    data['truth'] = np.concatenate([r.h[r.frames] for r in dev])
    keep = (data['frame']-25)%17==0
    subset = {key:v[keep] for key,v in data.items()}
    res = solve_panel(subset, 1, CHECK, extra_start=archive['beam'][keep])
    old = posterior_scores(subset, archive['beam'][keep],1)
    new = posterior_scores(subset, res['beam'],1)
    empirical = res['wsr']-archive['wsr'][keep]
    summary = dict(protocol_id=PROTOCOL_ID, frames=int(keep.sum()), stronger_budget=CHECK,
                   frozen_budget=LARGE, common_posterior_draws=256,
                   stronger_warm_start='frozen beam as ninth candidate after two deterministic and six random starts',
                   common_posterior_gain=float((new-old).mean()), true_wsr_change=float(empirical.mean()),
                   median_absolute_true_change=float(np.median(abs(empirical))),
                   frozen_budget_cap_fraction=float(np.mean(archive['iterations']==LARGE['steps'])),
                   stronger_budget_cap_fraction=float(np.mean(res['iterations']==CHECK['steps'])),
                   mean_true_wsr_after=float(res['wsr'].mean()), mean_true_wsr_before=float(archive['wsr'][keep].mean()))
    write_json(folder/'convergence.json',summary)
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', help='run name below results/optimization-v2/prediction')
    p.add_argument('--latency', action='store_true')
    p.add_argument('--interface',action='store_true')
    p.add_argument('--stride', type=int, default=1)
    args = p.parse_args()
    verify(OUT/args.folder, args.latency,args.stride,args.interface)
