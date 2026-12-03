"""Separate changes to the magnitude, four-port direction and uncertainty of K8 rows."""
import json
import argparse

from .predict_study import (LARGE,OUT,PROTOCOL_ID,aggregate,load_routes,paired_maps,
                            parallel_solve,save_npz,write_json)
import numpy as np


def intervals(folder):
    path=folder/'ablation.json'
    record=json.loads(path.read_bytes())
    original=json.loads((OUT/'k8-fb-4-1e-05-backtest-risk'/'summary.json').read_bytes())['map_wsr']
    contributions=record['per_map_attribution']
    record['map_paired_component_ci95']={key:paired_maps([
        {m:original[m]+values[key] for m,values in contributions.items()}],original)['ci95']
        for key in record['attribution']}
    write_json(path,record)
    print(record['map_paired_component_ci95'],flush=True)


def run(only_intervals=False):
    folder=OUT/'k8-residual-transfer'
    if only_intervals:
        return intervals(folder)
    base=OUT/'k8-fb-4-1e-05-backtest-risk'
    with np.load(base/'dev-posterior.npz') as a, np.load(folder/'dev-posterior.npz') as b:
        data={key:a[key] for key in ('map_id','route','frame','covariance','weights','noise_w')}
        for key in ('map_id','route','frame','weights','noise_w'):
            np.testing.assert_array_equal(a[key],b[key])
        mu0,mu1=a['mean'],b['mean']
    data['truth']=np.concatenate([r.h[r.frames] for r in load_routes('dev')])
    p0=np.linalg.norm(mu0,axis=-1,keepdims=True)
    p1=np.linalg.norm(mu1,axis=-1,keepdims=True)
    # Align the new spatial direction to the old row phase before mixing. Track
    # the finite-quadrature/special-initialization effect of restoring its gauge.
    dir0=np.where(p0>0,mu0/np.maximum(p0,1e-35),mu1/np.maximum(p1,1e-35))
    dir1=np.where(p1>0,mu1/np.maximum(p1,1e-35),dir0)
    dir1=dir1*np.exp(1j*np.angle((dir1.conj()*dir0).sum(-1)))[...,None]
    rows={}
    rows['original']=json.loads((base/'summary.json').read_bytes())['map_wsr']
    rows['new_posterior']=json.loads((folder/'summary.json').read_bytes())['map_wsr']
    all_scores={}
    for name,mean in [('new_magnitude',dir0*p1),('new_direction',dir1*p0),
                      ('new_spatial_mean',dir1*p1),('new_mean',mu1)]:
        data['mean']=mean
        res=parallel_solve(data,1.,LARGE)
        rows[name]=aggregate(data['map_id'],data['route'],res['wsr'])['map_wsr']
        all_scores[name]=res['wsr']
    save_npz(folder/'ablation-frame-scores.npz',**{key:data[key] for key in ('map_id','route','frame')},**all_scores)
    original=rows['original']
    diff={name:paired_maps([row],original) for name,row in rows.items()}
    by_map={}
    for m,score in original.items():
        magnitude=rows['new_magnitude'][m]
        direction=rows['new_direction'][m]
        both=rows['new_spatial_mean'][m]
        by_map[m]=dict(magnitude=.5*(magnitude-score+both-direction),
                       direction=.5*(direction-score+both-magnitude),
                       finite_gauge_sensitivity=rows['new_mean'][m]-both,
                       recalibration=rows['new_posterior'][m]-rows['new_mean'][m])
    means={key:float(np.mean([v[key] for v in by_map.values()])) for key in next(iter(by_map.values()))}
    write_json(folder/'ablation.json',dict(protocol_id=PROTOCOL_ID,dev_frames=len(data['frame']),budget=LARGE,
               convention='Magnitude and direction marginal effects averaged over both replacement orders at the original covariance. '
                          'Add the new covariance as the last replacement. Includes any finite-sample solver changes.',
               per_method=diff,per_map_attribution=by_map,attribution=means))
    print(means,flush=True)
    intervals(folder)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--intervals',action='store_true')
    run(p.parse_args().intervals)
