"""Does causal per-link direction change predict which spatial posterior to use?"""
import argparse
import numpy as np
from d2d_beamforming.simulation import ROOT,TX_POWER
from d2d_beamforming.metrics import score_physical
from d2d_history.data import load_routes
from d2d_history.baseline import batch,aggregate,write_json,save_npz
from .predict_transfer import design,correction
from .predict_risk import posterior
from .confirmation_engine import protected
OUT=ROOT/'results/optimization-v2'

def change(x):
    old=x[:,-2].astype(complex);last=x[:,-1].astype(complex)
    denom=(abs(old)**2).sum(-1)*(abs(last)**2).sum(-1)
    val=np.divide(abs((old.conj()*last).sum(-1))**2,denom,out=np.ones_like(denom),where=denom>0)
    return (1-val).clip(0,1),denom>0

def thresholds():
    stable=[]
    for r in load_routes('train'):
        x=batch(r,4,r.frames)
        delta,valid=change(x)
        valid[:,np.arange(8),np.arange(8)]=False
        stable.append(delta[valid])
    return np.quantile(np.concatenate(stable),[.25,.50,.75]).tolist()

def analytic(x):
    k=x.shape[1]
    if k==8:
        with np.load(OUT/'prediction/k8-residual-transfer/calibration.npz') as d:
            base,g,ramp,scale,X=design(x)
            m=base+d['beta']*correction(X,g,d['coef'],ramp,scale)
            c=d['covariance'][g]*ramp[..., :,None].conj()*ramp[...,None,:]*scale[...,None,None]**2*d['inflation']
            return m,c
    with np.load(OUT/f'prediction/k{k}-multiscale-2.0-1e-05-backtest-risk/calibration.npz') as d:
        m,c=posterior(x,('multiscale',2.,1e-5),d['covariance'])
        return m,c*d['inflation']

def run(model,seed,steps):
    loc=('rank-transfer' if model=='hidden-fb-risk-t512' else 'rank-transfer-'+model)
    with np.load(OUT/loc/f'seed-{seed}/hidden-decoded.npz') as d:
        x,mu,cov,wt,ids=[d[s] for s in ('history_norm','mean_norm','cov_norm','weights','ids')]
    k=x.shape[1];tau=thresholds()[1];rows={};off=0
    for r in load_routes('dev'):
        for frames in np.array_split(r.frames,5):
            sl=slice(off,off+len(frames));off=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in frames])
            l,lc=mu[sl].astype(complex),cov[sl].astype(complex)
            a,ac=analytic(x[sl])
            a=a*np.exp(1j*np.angle((a.conj()*l).sum(-1)))[...,None]
            motion,valid=change(x[sl])
            g=motion/(motion+max(tau,1e-12));g[~valid]=.5
            for name,alpha in [('analytic',np.zeros_like(g)),('learned',np.ones_like(g)),('half',np.full_like(g,.5)),
                               ('higher-learned',g),('lower-learned',1-g)]:
                aa=alpha[...,None]
                m=l*aa+a*(1-aa)
                diff=l-a
                c=alpha[...,None,None]*lc+(1-alpha[...,None,None])*ac
                c+=(alpha*(1-alpha))[...,None,None]*diff.conj()[..., :,None]*diff[...,None,:]
                w=protected(m,c,wt[sl].astype(float),steps)
                s=score_physical(r.h[frames],w,r.weights,r.noise_w)[1]
                rows.setdefault(name,[]).append((s,w))
    directory=OUT/'motion-gate'/model/f'seed-{seed}'/f'steps-{steps}';directory.mkdir(parents=True,exist_ok=True)
    summary={}
    for name,items in rows.items():
        s,w=[np.concatenate(a) for a in zip(*items)]
        summary[name]=aggregate(*ids[:,:2].T,s)
        save_npz(directory/(name+'.npz'),map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=w,wsr=s)
    write_json(directory/'summary.json',dict(k=k,seed=seed,train_cross_link_median=tau,steps=steps,results=summary))
    print({n:r['mean_wsr_bit_s_hz'] for n,r in summary.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='hidden-fb-risk-t512');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=4);args=p.parse_args();run(args.model,args.seed,args.steps)
