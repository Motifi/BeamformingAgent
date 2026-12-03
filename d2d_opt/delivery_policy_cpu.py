"""Independent complex128 array reference for the deployed protected-start solver."""
import argparse
import json

import numpy as np

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .delivery_solver import CAL,OUT
from .portfolio import ConditionalObjective,protected_candidates,conventional


def run(policy,n_draws,steps):
    base=CAL.with_name(policy)
    with np.load(base/'dev-posterior.npz') as data:
        scale=TX_POWER/data['noise_w']
        mu=data['mean']*np.sqrt(scale)[:,None,None,None]
        cov=data['covariance']*scale[:,None,None,None,None]
        weights=data['weights']
        keys=np.column_stack([data[key] for key in ('map_id','route','frame')])
    routes=load_routes('dev')
    np.testing.assert_array_equal(keys,[(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    w=[]
    ix=np.arange(8)
    for start in range(0,len(keys),4):
        chunk=slice(start,start+4)
        mean,risk,weight=mu[chunk],cov[chunk],weights[chunk]
        options=protected_candidates(mean,risk,weight)
        scores=[]
        for j in range(0,options.shape[1],32):
            v=options[:,j:j+32]
            y=np.einsum('brtp,bktp->bkrt',mean,v)
            power=abs(y)**2
            err=np.einsum('bkti,brtij,bktj->bkrt',v.conj(),risk,v).real.clip(min=0)
            signal=power[:,:,ix,ix]
            power[:,:,ix,ix]=0
            scores.append((weight[:,None]*np.log1p(signal/(1+(power+err).sum(-1)))).sum(-1))
        best=np.argsort(-np.concatenate(scores,axis=1),axis=1,kind='stable')[:,:4]
        top=options[np.arange(len(mean))[:,None],best]
        starts=np.concatenate([conventional(mean),top],axis=1)
        obj=ConditionalObjective(mean,risk,weight,n_draws)
        _,beam,_=next(obj.trajectories(starts,[steps]))
        w.append(beam)
    w=np.concatenate(w)
    truth=np.concatenate([r.h[r.frames] for r in routes])
    value=score_physical(truth,w,weights,TX_POWER/scale)[1]
    report=aggregate(keys[:,0],keys[:,1],value)
    folder=OUT/'policies'/policy/'cpu'/f'd{n_draws}-t4-s{steps}'
    folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/'frames.npz',keys=keys,wsr=value,beam=w)
    write_json(folder/'summary.json',dict(policy=policy,draws=n_draws,steps=steps,**report))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',default='k8-residual-transfer')
    p.add_argument('--draws',default=32,type=int)
    p.add_argument('--steps',default=8,type=int)
    args=p.parse_args()
    run(args.policy,args.draws,args.steps)
