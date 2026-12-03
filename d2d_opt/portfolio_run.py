"""Score protected-receiver initializations on the complete registered development panel."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from d2d_beamforming.metrics import score_physical, TX_POWER
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import load_routes,PROTOCOL_ID
from d2d_history.statistics import paired_maps
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional


def run(k,marks,posterior=None,reference=None,tag=None):
    directory=ROOT/'results/optimization-v2/portfolio'/(tag or f'k{k}')
    directory.mkdir(parents=True,exist_ok=True)
    folder=Path(reference) if reference else ROOT/'results/history-v1/baseline'/f'k{k}'
    meta=json.loads((folder/'summary.json').read_bytes())
    if file_digest(folder/'dev-posterior.npz')!=meta['posterior_sha256']:
        raise ValueError('Changed reference posterior')
    posterior=Path(posterior) if posterior else folder/'dev-posterior.npz'
    posterior_hash=file_digest(posterior)
    with np.load(posterior) as a:
        data={key:a[key] for key in a.files}
    with np.load(folder/'dev-beams.npz') as a:
        gold=a['beam']
        archived_wsr=a['wsr']
        refkeys=list(zip(a['map_id'].astype(str),a['route'].astype(str),a['frame'].astype(int)))
    raw=load_routes('dev')
    if 'frame' not in data: data['frame']=data['send_frame']
    data['frame']=data['frame'].astype(int)
    keys=list(zip(data['map_id'].astype(str),data['route'].astype(str),data['frame']))
    assert keys==refkeys==[(str(r.map_id),str(r.route_id),f) for r in raw for f in r.frames]
    traces={s:dict(beam=[],conditional=[],wsr=[]) for s in marks}
    offset=0
    started=perf_counter()
    for r in raw:
        for frames in np.array_split(r.frames,3):
            idx=slice(offset,offset+len(frames))
            factor=TX_POWER/r.noise_w
            mu=data['mean'][idx]*np.sqrt(factor)
            cov=data['covariance'][idx]*factor
            weights=np.tile(r.weights,(len(frames),1))
            np.testing.assert_allclose(weights,data['weights'][idx],rtol=2e-6)
            np.testing.assert_allclose(data['noise_w'][idx],r.noise_w,rtol=2e-6,atol=0.)
            mu=mu.astype(np.complex128)
            cov=cov.astype(np.complex128)
            objective=ConditionalObjective(mu,cov,weights,64)
            candidates=protected_candidates(mu,cov,weights)
            w=top_candidates(objective,candidates,4)
            start=np.concatenate((conventional(mu),w),axis=1)
            for steps,beam,conditional in objective.trajectories(start,marks):
                _,score,_=score_physical(r.h[frames],beam,r.weights,r.noise_w)
                row=traces[steps]
                row['beam'].append(beam)
                row['conditional'].append(conditional)
                row['wsr'].append(score)
            np.testing.assert_allclose(score_physical(r.h[frames],gold[idx],r.weights,r.noise_w)[1],
                                       archived_wsr[idx],rtol=2e-7,atol=1e-6)
            offset+=len(frames)
    summary={}
    for steps,items in traces.items():
        arrays={key:np.concatenate(vals) for key,vals in items.items()}
        stats=aggregate(data['map_id'],data['route'],arrays['wsr'])
        summary[steps]=dict(wsr=stats['mean_wsr_bit_s_hz'],paired=paired_maps([stats['map_wsr']],meta['map_wsr']),
                            conditional=float(arrays['conditional'].mean()))
        print(steps,summary[steps]['wsr'],summary[steps]['paired']['ci95'],flush=True)
        save_npz(directory/f'beams-{steps}.npz',protocol_id=PROTOCOL_ID,
                 **{tag:data[tag] for tag in ('map_id','route','frame')},**arrays)
    write_json(directory/f'summary-{max(marks)}.json',dict(protocol=PROTOCOL_ID,k=k,results=summary,
         seconds=perf_counter()-started,posterior_sha256=posterior_hash,reference_posterior_sha256=meta['posterior_sha256'],
         reference_folder=str(folder),posterior_file=str(posterior),scored_candidates=420,
         candidate_selection='64 conditional draws, two protected-set constructions for all subsets of size 2,3,4,5. Top four and two conventional starts. Per-step best on conditional objective.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--k',type=int,default=8)
    p.add_argument('--steps',type=int,nargs='+',default=[0,4,16,64])
    p.add_argument('--posterior',type=Path,help='Physical posterior to solve. Only development IDs accepted.')
    p.add_argument('--reference',type=Path,help='Scored same-history WMMSE folder')
    p.add_argument('--tag',help='Distinct output directory under the portfolio folder')
    args=p.parse_args()
    if (args.posterior or args.reference) and not args.tag: p.error('--tag required with non-default inputs')
    run(args.k,sorted(set(args.steps)),args.posterior,args.reference,args.tag)
