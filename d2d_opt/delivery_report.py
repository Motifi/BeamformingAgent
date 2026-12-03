"""Rescore every stored K8 model delivery and audit the four-port WMMSE kernels."""
import argparse
import json

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_history.baseline import aggregate,write_json
from d2d_history.baseline_solver import sphere, solve, draws as posterior_draws
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .delivery import OUT
from .delivery_solver import CAL,FourPort,features


def report():
    routes=load_routes('dev')
    keys=np.asarray([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    latency={mode:[] for mode in ('eager','graph')}
    plain,graph,wsr_diffs,rows=[],[],[],[]
    for seed in (0,1,2):
        with np.load(OUT/'full'/f'seed-{seed}'/'frames.npz') as data:
            np.testing.assert_array_equal(keys,data['keys'])
            start=0
            rate,held={},{m:[] for m in latency}
            for mode in latency:
                beam=data[mode]
                all_scores=[]
                start=0
                for r in routes:
                    end=start+len(r.frames)
                    w=beam[start:end]
                    _,score,_=score_physical(r.h[r.frames],w,r.weights,r.noise_w)
                    first=np.broadcast_to(w[:1],w.shape)
                    held[mode].extend(score_physical(r.h[r.frames],first,r.weights,r.noise_w)[1])
                    all_scores.extend(score)
                    start=end
                rate[mode]=np.asarray(all_scores)
                latency[mode].extend(data[f'{mode}_ms'])
            diff=rate['graph']-rate['eager']
            wsr_diffs.extend(diff)
            per=[]
            for mode in latency:
                per.append(aggregate(keys[:,0],keys[:,1],rate[mode]))
            plain.append(per[0]['map_wsr'])
            graph.append(per[1]['map_wsr'])
            rows.append(dict(seed=seed,eager=per[0],graph=per[1],abs_wsr_error_mean=float(abs(diff).mean()),
                             abs_wsr_error_p99=float(np.percentile(abs(diff),99)),
                             abs_wsr_error_max=float(abs(diff).max()),
                             **{f'{k}_first_beam':aggregate(keys[:,0],keys[:,1],v) for k,v in ((m,np.asarray(x)) for m,x in held.items())}))
    pooled={m:dict(zip(('p50_ms','p95_ms','p99_ms'),np.percentile(v,[50,95,99])))
            |dict(by_12ms=int((np.asarray(v)<=12).sum()),calls=len(v)) for m,v in latency.items()}
    eager_maps={k:float(np.mean([s[k] for s in plain])) for k in plain[0]}
    final=dict(protocol=PROTOCOL_ID,seeds=rows,latency=pooled,
               paired_graph_minus_eager=paired_maps(graph,eager_maps),
               absolute_frame_wsr_delta=dict(mean=float(np.mean(np.abs(wsr_diffs))),
                    p99=float(np.percentile(np.abs(wsr_diffs),99)),max=float(np.max(np.abs(wsr_diffs)))))
    write_json(OUT/'full'/'paired-summary.json',final)
    print(pooled,final['absolute_frame_wsr_delta'],flush=True)


def audit():
    r=load_routes('dev')[0]
    with np.load(CAL/'calibration.npz') as p:
        prior=p['covariance']*p['inflation']
    x=features(r.h[r.frames[0]-8:r.frames[0]],r.weights,r.noise_w,prior,16)
    sampled=x[2]
    matrix=np.einsum('drtq,drtp->rtqp',sampled.conj(),sampled).reshape(-1,4,4)
    matrix=np.concatenate([matrix,np.zeros((1,4,4)),np.diag([0.,2.,3.,4.])[None]])
    rng=np.random.default_rng(0)
    rhs=rng.normal(size=matrix.shape[:2])+1j*rng.normal(size=matrix.shape[:2])
    rhs[-2]=0
    rhs[-1]=[0,0,.1,0]
    algebra=FourPort()
    mat=torch.from_numpy(matrix).cuda()
    s,u=algebra.eig(mat)
    eigen=s.cpu().numpy()
    vectors=u.cpu().numpy()
    expected=np.linalg.eigvalsh(matrix)
    residual=matrix@vectors-vectors*eigen[:,None,:]
    norm=np.linalg.norm(matrix,axis=(-1,-2)).clip(min=1)
    np.testing.assert_allclose(eigen,expected,atol=1e-7,rtol=1e-9)
    np.testing.assert_allclose((np.linalg.norm(residual,axis=(-1,-2))/norm),0,atol=2e-13)
    gpu=algebra.sphere(mat,torch.from_numpy(rhs).cuda()).cpu().numpy()
    cpu=sphere(matrix,rhs)
    obj=lambda w:(w.conj()*(matrix@w[...,None])[...,0]).sum(-1).real-2*(w.conj()*rhs).sum(-1).real
    errors=abs(obj(cpu)-obj(gpu))
    np.testing.assert_allclose(obj(cpu),obj(gpu),rtol=1e-8,atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(gpu,axis=-1),1.,rtol=2e-14,atol=2e-14)
    result=dict(examples=len(rhs),hard_cases=2,max_relative_eigen_residual=float((np.linalg.norm(residual,axis=(-1,-2))/norm).max()),
                max_absolute_quadratic_objective_difference=float(errors.max()))
    write_json(OUT/'solver'/'kernel-audit.json',result)
    print(result,flush=True)

def solver_report():
    dev=load_routes('dev')
    keys=np.asarray([(r.map_id,r.route_id,f) for r in dev for f in r.frames])
    location=OUT/'solver'/'full'
    policies={}
    refresh={}
    for filename in sorted(location.glob('*/summary.json')):
        row=json.loads(filename.read_bytes())
        args=row['args']
        with np.load(filename.with_name('frames.npz')) as p:
            np.testing.assert_array_equal(keys,p['keys'])
            scores=p['wsr']
            beam=p['beam']
        stats=aggregate(keys[:,0],keys[:,1],scores)
        np.testing.assert_allclose(stats['mean_wsr_bit_s_hz'],row['mean_wsr_bit_s_hz'])
        held=[]
        start=0
        for r in dev:
            first=np.broadcast_to(beam[start:start+1],(len(r.frames),8,4))
            held.extend(score_physical(r.h[r.frames],first,r.weights,r.noise_w)[1])
            start+=len(r.frames)
        stale=aggregate(keys[:,0],keys[:,1],np.asarray(held))
        refresh[filename.parent.name]=dict(first_beam=stale,
            paired_update_minus_first=paired_maps([stats['map_wsr']],stale['map_wsr']))
        policy=(args['risk'],args['protected'],args['draws'],args['steps'],args['top'])
        policies[policy]=row
    paired={}
    for (risk,protect,draws,steps,top),row in policies.items():
        if protect and (risk,False,draws,steps,top) in policies:
            other=policies[risk,False,draws,steps,top]
            paired[f'protected_minus_random_risk{int(risk)}_d{draws}_s{steps}']=paired_maps([row['map_wsr']],other['map_wsr'])
        if risk and (False,protect,draws,steps,top) in policies:
            other=policies[False,protect,draws,steps,top]
            paired[f'backtest_minus_plain_protected{int(protect)}_d{draws}_s{steps}']=paired_maps([row['map_wsr']],other['map_wsr'])
    if not policies:
        raise RuntimeError('No full development panels')
    write_json(location/'comparisons.json',paired)
    write_json(location/'route-first.json',refresh)
    print([(k,v['difference'],v['ci95']) for k,v in paired.items()],flush=True)
    ref=next((x for x in policies if not x[1]),None)
    if ref is None:
        return
    risk,_,draws,steps,top=ref
    cal=CAL.with_name(CAL.name+'-backtest-risk') if risk else CAL
    name=f'{"risk" if risk else "plain"}-ordinary-d{draws}-t{top}-s{steps}'
    from d2d_beamforming.metrics import TX_POWER
    with np.load(cal/'dev-posterior.npz') as raw:
        scaling=TX_POWER/raw['noise_w']
        means=raw['mean']*np.sqrt(scaling)[:,None,None,None]
        cov=raw['covariance']*scaling[:,None,None,None,None]
        weights=raw['weights']
    true=np.concatenate([r.h[r.frames] for r in dev])
    with np.load(location/name/'frames.npz') as p:
        gpu_beams,gpu=p['beam'],p['wsr']
    beam,expected=[],[]
    for start in range(0,len(keys),16):
        part=slice(start,start+16)
        cpu_w,cpu_obj,*_=solve(means[part],cov[part],weights[part],count=draws,steps=steps,random_starts=top,fixed_steps=True)
        beam.append(cpu_w)
        h=posterior_draws(means[part],cov[part],draws)
        rx=np.einsum('ndrtp,ntp->ndrt',h,gpu_beams[part]/np.sqrt(TX_POWER))
        power=abs(rx)**2
        direct=power.diagonal(axis1=-2,axis2=-1).copy()
        power[:,:,np.arange(8),np.arange(8)]=0.
        gpu_obj=(weights[part,None,:]*np.log2(1+direct/(1+power.sum(-1)))).sum(-1).mean(-1)
        expected.extend(cpu_obj-gpu_obj)
    cpu=score_physical(true,np.concatenate(beam),weights,TX_POWER/scaling)[1]
    diff=cpu-gpu
    result=dict(method=name,calls=len(cpu),frames_within_1e_minus_5=int((abs(diff)<=1e-5).sum()),
                signed_true_wsr_difference=float(diff.mean()),
                conditional_score_abs_difference_mean=float(np.abs(expected).mean()),
                conditional_score_abs_difference_max=float(np.abs(expected).max()),
                per_map_gpu_minus_cpu=paired_maps([aggregate(keys[:,0],keys[:,1],gpu)['map_wsr']],
                    aggregate(keys[:,0],keys[:,1],cpu)['map_wsr']),
                max_absolute_true_wsr_difference=float(abs(diff).max()),
                mean_absolute_true_wsr_difference=float(abs(diff).mean()))
    write_json(location/'cpu-parity.json',result)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel-audit',action='store_true')
    parser.add_argument('--solver-report',action='store_true')
    options=parser.parse_args()
    if options.kernel_audit:
        audit()
    elif options.solver_report:
        solver_report()
    else:
        report()
