"""Test the shape of train-only conditional errors at fixed learned mean and covariance."""
import argparse
import numpy as np
from scipy.stats import qmc
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT
from d2d_history.data import load_routes
from d2d_history.baseline import aggregate,write_json,save_npz
from .predict_transfer import design,correction
from .predict_risk import conditioning
from .predict_doppler import predict
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional

OUT=ROOT/'results/optimization-v2'
def her(m): return (m+m.conj().swapaxes(-1,-2))*.5
def root(cov,inverse=False):
    d,v=np.linalg.eigh(her(cov))
    if inverse:
        floor=np.maximum(1e-18,1e-7*np.maximum(0,d[...,-1:]))
        e=np.where(d>floor,1/np.sqrt(d.clip(min=1e-24)),0.)
    else:e=np.sqrt(d.clip(min=0.))
    return (v*e[...,None,:])@v.conj().swapaxes(-1,-2)

class Errors:
    def __init__(self,k,count):
        self.k=k; self.count=count
        if k==8:
            folder=OUT/'empirical-risk-transfer-k8'
            with np.load(OUT/'prediction/k8-residual-transfer/calibration.npz') as d:
                self.reg={s:d[s] for s in ('beta','coef')}
        else: folder=OUT/f'empirical-risk-k{k}'
        with np.load(folder/'train-residuals.npz') as d:self.table=d['residual']
        self.uid=(qmc.Sobol(64,scramble=True,seed=71032).random_base2(int(np.log2(count)))
                  .reshape(count,8,8)*self.table.shape[1]).astype(int)
    def samples(self,x,mu,cov,mode):
        if self.k==8:
            base,g,ramp,scale,X=design(x)
            base+=self.reg['beta']*correction(X,g,self.reg['coef'],ramp,scale)
        else:
            par=('multiscale',2.,1e-5)
            base=predict(x,par);g,ramp,power=conditioning(x,par);scale=np.sqrt(power)
        z=base*ramp.conj()
        anchor=np.take_along_axis(z,np.abs(z).argmax(-1)[...,None],axis=-1)
        rotate=np.exp(1j*np.angle((base.conj()*mu).sum(-1)))[...,None]
        errors=self.table[g[:,None],self.uid[None]]*(scale[...,None]*ramp*np.exp(1j*np.angle(anchor))*rotate)[:,None]
        errors=errors.transpose(0,2,3,1,4)
        centered=errors-errors.mean(-2,keepdims=True)
        empirical=her(centered.conj().swapaxes(-2,-1)@centered/self.count)
        if mode=='matched':
            centered=centered@root(empirical,True)@root(cov)
        elif mode=='pooled':
            centered=centered*(.5 if self.k<24 else 1.)
        elif mode=='blend':
            scaled=centered*(.5 if self.k<24 else 1.)
            centered=.5*(scaled+centered@root(empirical,True)@root(cov))
        else: raise ValueError(mode)
        return mu[:,None]+centered.transpose(0,3,1,2,4)

def run(model,seed,mode,draws,steps):
    f=OUT/('rank-transfer' if model=='hidden-fb-risk-t512' else 'rank-transfer-'+model)/f'seed-{seed}'/'hidden-decoded.npz'
    with np.load(f) as d: x,mu,cov,weight,ids=[d[s] for s in ('history_norm','mean_norm','cov_norm','weights','ids')]
    k=x.shape[1]; sampler=Errors(k,draws)
    records={s:[] for s in steps}
    offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,5):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,i) for i in fs])
            m=mu[sl].astype(complex);c=cov[sl].astype(complex);wt=weight[sl].astype(float)
            h=sampler.samples(x[sl],m,c,mode)
            delta=h-m[:,None]
            cm=np.einsum('bsrti,bsrtj->brtij',delta.conj(),delta,optimize=True)/draws
            obj=ConditionalObjective(m,cm,wt,draws,samples=h)
            use=top_candidates(obj,protected_candidates(m,cm,wt),4)
            init=np.concatenate((conventional(m),use),axis=1)
            for s,v,_ in obj.trajectories(init,steps):
                real=score_physical(r.h[fs],v,r.weights,r.noise_w)[1]
                records[s].append((v,real))
    out=OUT/'hidden-empirical'/model/f'seed-{seed}'/f'{mode}-n{draws}';out.mkdir(parents=True,exist_ok=True)
    result={}
    for s,l in records.items():
        v,real=[np.concatenate(a) for a in zip(*l)]
        save_npz(out/f'beams-{s}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=v,wsr=real)
        result[s]=aggregate(*ids[:,:2].T,real)
    write_json(out/'summary.json',dict(k=k,mode=mode,seed=seed,draws=draws,results=result))
    print(model,seed,mode,[(s,r['mean_wsr_bit_s_hz']) for s,r in result.items()],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='hidden-fb-risk-t512');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--mode',nargs='+',default=['matched','pooled','blend'])
    p.add_argument('--steps',type=int,nargs='+',default=[0,4,16]);p.add_argument('--draws',type=int,default=64)
    a=p.parse_args()
    for mode in a.mode:run(a.model,a.seed,mode,a.draws,sorted(set(a.steps)))
