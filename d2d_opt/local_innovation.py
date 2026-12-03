"""Test train-supervised short-window directional innovations on a decoded LFM posterior."""
import argparse
import functools
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .predict_nonlinear import load_predictor
from .motion_gate import analytic,OUT
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional
from .rate_rank import Ranker,candidates

def rotate(row,ref):
    return row*np.exp(1j*np.angle((row.conj()*ref).sum(-1)))[...,None]
def means(x,l,mode,forecaster):
    short=x[:,-8:]
    nl=forecaster(short)
    base,_=analytic(short)
    if mode.startswith('mix'):
        a=float(mode[3:]);return (1-a)*l+a*rotate(nl,l)
    if mode.startswith('add'):
        a=float(mode[3:])
        relative=rotate(nl,base)-base
        update=relative*np.exp(1j*np.angle((base.conj()*l).sum(-1)))[...,None]
        y=l+a*update
        return y*np.linalg.norm(l,axis=-1,keepdims=True)/np.maximum(1e-25,np.linalg.norm(y,axis=-1,keepdims=True))
    raise ValueError(mode)
def run(model,seed,modes,steps,ranking,fit_folder=None):
    loc='rank-transfer' if model=='hidden-fb-risk-t512' else 'rank-transfer-'+model
    with np.load(OUT/loc/f'seed-{seed}/hidden-decoded.npz') as d:
        x,mu,cov,wt,ids=[d[s] for s in ('history_norm','mean_norm','cov_norm','weights','ids')]
    k=x.shape[1]
    forecaster=load_predictor(seed=seed) if fit_folder is None else load_predictor(fit_folder)
    net=Ranker(58).eval()
    rank_folder=OUT/f'rate-rank-latest{k}'/'s512-stride4'/f'seed-{seed}'
    net.load_state_dict(torch.load(rank_folder/'ranker.pt',weights_only=True,map_location='cpu'))
    rows={mode:[] for mode in modes};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,5):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,i) for i in fs])
            l,c,weights=mu[sl].astype(complex),cov[sl].astype(complex),wt[sl].astype(float)
            for mode in modes:
                m=means(x[sl],l,mode,forecaster)
                if ranking:
                    v,f,e=candidates(x[sl],weights,TX_POWER,None,None,False,decoded=(m,c),steps=steps,n_draws=32,alternatives=True)
                    pred=net(torch.from_numpy(f),torch.from_numpy(e)).numpy()
                    w=v[np.arange(len(m)),(pred*weights[:,None]).sum(-1).argmax(-1)]
                else:
                    obj=ConditionalObjective(m,c,weights,64)
                    top=top_candidates(obj,protected_candidates(m,c,weights),4)
                    _,w,_=next(obj.trajectories(np.concatenate((conventional(m),top),axis=1),[steps]))
                real=score_physical(r.h[fs],w,r.weights,r.noise_w)[1]
                rows[mode].append((w,real))
    dest=OUT/'local-innovation'/model/f'seed-{seed}'/f'r{steps}-rank{int(ranking)}'
    dest.mkdir(parents=True,exist_ok=True)
    result={}
    for mode,items in rows.items():
        w,s=[np.concatenate(ar) for ar in zip(*items)]
        save_npz(dest/(mode+'.npz'),map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],wsr=s,beam=w)
        result[mode]=aggregate(*ids[:,:2].T,s)
    write_json(dest/'summary.json',dict(k=k,source_model=model,seed=seed,fit_folder=str(fit_folder),
        ranker='matched-history',proposals='multiple' if ranking else 'single',results=result))
    print(model,seed,{s:v['mean_wsr_bit_s_hz'] for s,v in result.items()},flush=True)
if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',default='hidden-fb-risk-t512')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--modes',nargs='+',default=['add0','add0.5','add1','mix0.5','mix1'])
    p.add_argument('--steps',type=int,default=4);p.add_argument('--ranking',action='store_true')
    p.add_argument('--fit-folder',type=Path);a=p.parse_args();torch.set_num_threads(2)
    with torch.inference_mode():run(a.model,a.seed,a.modes,a.steps,a.ranking,a.fit_folder)
