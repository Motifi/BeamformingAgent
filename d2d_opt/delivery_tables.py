"""Summarize batch-one physical deliveries and per-frame numerical reproducibility."""
import json

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .delivery import OUT


def latencies(wall):
    ms=np.concatenate(wall)
    p50,p95,p99=np.percentile(ms,[50,95,99])
    return dict(calls=len(ms),p50_ms=p50,p95_ms=p95,p99_ms=p99,
                by_12ms=int((ms<=12).sum()),by_12ms_fraction=float((ms<=12).mean()))


def summarize():
    rows={}
    dev=load_routes('dev')
    controls={}
    for transfer in sorted((OUT/'solver/policies').glob('*/full/risk-protected-d32-t4-s8')):
        record=json.loads((transfer/'summary.json').read_bytes())
        with np.load(transfer/'frames.npz') as data:
            w,keys,wsr,ms=data['beam'],data['keys'],data['wsr'],data['latency_ms']
        expected_keys=np.array([(r.map_id,r.route_id,int(f)) for r in dev for f in r.frames])
        np.testing.assert_array_equal(keys,expected_keys)
        stale=[]
        start=0
        for r in dev:
            first=np.broadcast_to(w[start:start+1],(len(r.frames),8,4))
            stale.extend(score_physical(r.h[r.frames],first,r.weights,r.noise_w)[1])
            start+=len(r.frames)
        report=dict(wsr=record['mean_wsr_bit_s_hz'],first=aggregate(keys[:,0],keys[:,1],np.array(stale)),
                    map_wsr=record['map_wsr'],**latencies([ms]))
        report['update_minus_first']=paired_maps([report['map_wsr']],report['first']['map_wsr'])
        cpu_path=transfer.parents[1]/'cpu/d32-t4-s8/frames.npz'
        if cpu_path.exists():
            with np.load(cpu_path) as data:
                np.testing.assert_array_equal(keys,data['keys'])
                err=abs(wsr-data['wsr'])
            report['cpu_reference_abs_wsr_error']=dict(mean=float(err.mean()),max=float(err.max()))
        controls[record['k']]=record['policy']+'/MC32-protected-8'
        rows[controls[record['k']]]=report
    static=OUT/'static-full'
    if static.exists():
        timing,wsr,exact,maxabs=[],[],[],[]
        for path in sorted(static.glob('seed-*/summary.json')):
            row=json.loads(path.read_bytes())
            if row['calls']!=624:
                raise ValueError('Expected all registered development frames')
            with np.load(path.with_name('frames.npz')) as archive:
                timing.append(archive['graph_ms'])
            wsr.append(row['wsr'])
            exact.append(row['exact_beam_frames'])
            maxabs.append(row['max_abs_beam_diff'])
        rows['history-v1-static-graph']=dict(seeds=len(wsr),wsr=float(np.mean(wsr)),
                exact_beam_calls=sum(exact),max_abs_beam_diff=max(maxabs),**latencies(timing))
    learned=OUT/'learned'
    for directory in sorted(learned.glob('*/full')):
        for mode in ('eager','graph','graph-grouped'):
            data,ms,quality,held=[],[],[],[]
            for path in sorted(directory.glob(f'seed-*/{mode}/summary.json')):
                row=json.loads(path.read_bytes())
                if row['calls']!=624:
                    raise ValueError('Expected complete panel')
                with np.load(path.with_name('frames.npz')) as archive:
                    ms.append(archive['latency_ms'])
                data.append(row['args']['seed'])
                quality.append(row['mean_wsr_bit_s_hz'])
                held.append(row['route_first_reused']['mean_wsr_bit_s_hz'])
            if data:
                rows[directory.parent.name+'/'+mode]=dict(seeds=data,seed_wsr=quality,wsr=float(np.mean(quality)),
                    first_beam=float(np.mean(held)),per_frame_minus_first=float(np.mean(quality)-np.mean(held)),
                    **latencies(ms))
                if row['k'] in controls:
                    scores=[json.loads(p.read_bytes())['map_wsr'] for p in sorted(directory.glob(f'seed-*/{mode}/summary.json'))]
                    rows[directory.parent.name+'/'+mode]['paired_vs_matched_short_wmmse']=paired_maps(
                        scores,rows[controls[row['k']]]['map_wsr'])
        err,identical=[],0
        for grouped in sorted(directory.glob('seed-*/graph-grouped/frames.npz')):
            with np.load(grouped) as g,np.load(grouped.parents[1]/'graph/frames.npz') as ref:
                np.testing.assert_array_equal(g['keys'],ref['keys'])
                identical+=int((g['beam']==ref['beam']).all(axis=(-1,-2)).sum())
                err.extend(abs(g['wsr']-ref['wsr']))
        if err:
            rows[directory.parent.name+'/AR-grouping-parity']=dict(calls=len(err),
                identical_beams=identical,max_abs_wsr_delta=float(np.max(err)),mean_abs_wsr_delta=float(np.mean(err)))
        quality,err=[],[]
        for ref in sorted(directory.glob('seed-*/eager/frames.npz')):
            acc=ref.parents[1]/'graph'/'frames.npz'
            if not acc.exists():
                continue
            with np.load(ref) as e,np.load(acc) as g:
                np.testing.assert_array_equal(e['keys'],g['keys'])
                quality.extend(g['wsr']-e['wsr'])
                w=e['beam'].astype(np.complex128)
                v=g['beam'].astype(np.complex128)
                inner=(v.conj()*w).sum(-1,keepdims=True)
                aligned=v*np.where(abs(inner)>0,inner/np.maximum(abs(inner),1e-100),1)
                err.append(np.abs(aligned-w).max(axis=(-1,-2)))
        if quality:
            q=np.array(quality)
            rows[directory.parent.name+'/paired']=dict(calls=len(q),wsr_mean=float(q.mean()),
                wsr_absolute_mean=float(abs(q).mean()),wsr_absolute_p99=float(np.percentile(abs(q),99)),
                wsr_absolute_max=float(abs(q).max()),
                phase_aligned_beam_abs_max=float(np.concatenate(err).max()))
    for directory in sorted((OUT/'confirmation').glob('*/*/full')):
        paths=sorted(directory.glob('*/summary.json'))
        if not paths:
            continue
        ms,wsr,held,seeds=[],[],[],[]
        for path in paths:
            meta=json.loads(path.read_bytes())
            if meta['calls']!=624:
                raise ValueError('Expected complete confirmation-engine development panel')
            with np.load(path.with_name('frames.npz')) as z:
                ms.append(z['latency_ms'])
            seeds.append(meta['seed'])
            wsr.append(meta['mean_wsr_bit_s_hz'])
            held.append(meta['route_first']['mean_wsr_bit_s_hz'])
        tag='confirmation_engine/'+directory.parents[1].name+'/'+directory.parent.name
        rows[tag]=dict(spec=meta['spec'],seeds=seeds,seed_wsr=wsr,wsr=float(np.mean(wsr)),
                       first_beam=float(np.mean(held)),per_frame_minus_first=float(np.mean(wsr)-np.mean(held)),
                       **latencies(ms))
    strong=OUT/'strong-control/summary.json'
    if strong.exists():
        meta=json.loads(strong.read_bytes())
        with np.load(strong.with_name('frames.npz'),allow_pickle=False) as a:
            ms=a['cpu_elapsed_ms']
            k=np.column_stack([a['map_id'],a['route'],a['frame']])
            np.testing.assert_array_equal(k,np.array([(r.map_id,r.route_id,int(f)) for r in dev for f in r.frames]))
            np.testing.assert_allclose(a['tx_power_w'],1e-4,rtol=3e-5,atol=1e-10)
            score=aggregate(k[:,0],k[:,1],a['wsr'])['mean_wsr_bit_s_hz']
        np.testing.assert_allclose(score,meta['scores']['updated']['mean_wsr_bit_s_hz'],rtol=0,atol=1e-12)
        rows['locked-control/K24-empirical-WMMSE-CPU']=dict(wsr=score,first_beam=meta['scores']['first']['mean_wsr_bit_s_hz'],
            measurement='Pinned CPU with single-thread BLAS and concurrent host activity. See strong-control/summary.json.',**latencies([ms]))
    write_json(OUT/'latency-tables.json',rows)
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':
    summarize()
