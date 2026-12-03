"""Reuse the linear control's empirical solver and posterior scale for a nonlinear K8 mean."""
from time import perf_counter
import argparse
import json
import numpy as np
import torch
from scipy.stats import qmc

from .predict_nonlinear import load_predictor,seed_folder
from .predict_study import ROOT,PROTOCOL_ID,aggregate,batch,load_routes,paired_maps,save_npz,write_json
from .predict_risk import conditioning,phase_residual
from .portfolio import ConditionalObjective,conventional,protected_candidates,top_candidates
from d2d_beamforming.metrics import TX_POWER,score_physical


OLD=ROOT/'results/optimization-v2/empirical-risk-transfer-k8'


def coordinate(x,mu):
    g,ramp,scale=conditioning(x,('fb',4,1e-5))
    z=mu*ramp.conj()
    a=np.take_along_axis(z,np.abs(z).argmax(-1)[...,None],axis=-1)
    return g,ramp*np.exp(1j*np.angle(a))*np.sqrt(scale)[...,None],scale


def fit(net,folder):
    bins=[[] for _ in range(60)]
    for r in load_routes('train'):
        x=batch(r,8,r.frames);mu=net(x);g,t,s=coordinate(x,mu)
        err=phase_residual(mu,r.h[r.frames])*t.conj()/np.maximum(s[...,None],1e-35)
        for j in np.unique(g):
            z=err[(g==j)&(s>1e-35)]
            if len(z):bins[j].append(z.astype(np.complex64))
    pool=[np.concatenate(v) if v else np.empty((0,4),np.complex64) for v in bins]
    counts=np.array([len(v) for v in pool]);table=[]
    for j,v in enumerate(pool):
        if len(v)<16:v=np.concatenate(pool[j//6*6:j//6*6+6])
        v=v[np.argsort(np.linalg.norm(v,axis=-1),kind='stable')]
        table.append(v[np.minimum(len(v)-1,((np.arange(4096)+.5)*len(v)/4096).astype(int))])
    save_npz(folder/'train-residuals.npz',counts=counts,residual=np.stack(table))
    return np.stack(table)


def run(seed):
    start=perf_counter();torch.set_num_threads(2);net=load_predictor(seed=seed);folder=seed_folder(seed)
    old=np.load(OLD/'train-residuals.npz')['residual'];new=fit(net,folder)
    with np.load(folder/'dev-mean.npz') as a:mu=a['mean'];ids=np.column_stack([a[k] for k in ('map_id','route','frame')])
    with np.load(folder/'dev-wmmse.npz') as a:warm=a['beam']
    q=qmc.Sobol(64,scramble=True,seed=71032).random_base2(6).reshape(64,8,8)
    uid=(q*new.shape[1]).astype(int);score_rows=[[],[]];beam_rows=[[],[]];offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,4):
            x=batch(r,8,fs);sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            pred=mu[sl];g,t,_=coordinate(x,pred);gain=np.sqrt(TX_POWER/r.noise_w);wt=np.tile(r.weights,(len(x),1))
            for arm,table in enumerate([old,new]):
                h=pred[:,None]*gain+table[g[:,None],uid[None]]*t[:,None]*gain*.5
                mean=h.mean(1);delta=h-mean[:,None]
                cov=np.einsum('bsrti,bsrtj->brtij',delta.conj(),delta,optimize=True)/64
                obj=ConditionalObjective(mean,cov,wt,64,samples=h)
                top=top_candidates(obj,protected_candidates(mean,cov,wt),4)
                starts=np.concatenate([top,conventional(mean),warm[sl,None]/np.sqrt(TX_POWER)],axis=1)
                _,w,_=next(obj.trajectories(starts,[64]))
                rate=score_physical(r.h[fs],w,wt,r.noise_w)[1]
                score_rows[arm].extend(rate);beam_rows[arm].extend(w)
    rows=[aggregate(ids[:,0],ids[:,1],np.array(y)) for y in score_rows]
    b=json.loads((OLD/'dev-scale0.5-n64-steps64'/'summary.json').read_bytes())['methods']['64']
    refs=[paired_maps([s['map_wsr']],b['map_wsr']) for s in rows]
    changed_risk=paired_maps([rows[1]['map_wsr']],rows[0]['map_wsr'])
    for i,name in enumerate(['old-residuals','new-residuals']):
        save_npz(folder/f'empirical-{name}.npz',protocol_id=PROTOCOL_ID,map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=beam_rows[i],wsr=score_rows[i])
    write_json(folder/'empirical-evaluation.json',dict(protocol_id=PROTOCOL_ID,seed=seed,dev_frames=624,draws=64,steps=64,amplitude=.5,
             starts='4 pruned protected sets, MRT, leakage and the Gaussian WMMSE warm-start; same as linear control',
             reference='empirical-risk-transfer-k8/dev-scale0.5-n64-steps64',linear_reference=b,
             nonlinear_mean_old_table=refs[0],nonlinear_mean_new_table=refs[1],paired_refitted_risk=changed_risk,
             seconds=perf_counter()-start))
    print('old residuals',refs[0],'new residuals',refs[1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    run(p.parse_args().seed)
