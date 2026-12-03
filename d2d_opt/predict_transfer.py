"""Train a phase-equivariant linear map for the next four-port forecast residual."""
import argparse
import json
from time import perf_counter

from .predict_study import (GRID,LARGE,OUT,PROTOCOL_ID,aggregate,batch,digest,errors,load_routes,
                            paired_maps,parallel_solve,predict,reference_beams,save_npz,write_json)
from .predict_risk import BOUNDARIES,phase_residual
from d2d_history.baseline_predictor import link_features
import numpy as np

K=8
MEAN=('fb',4,1e-5)
PARENT=OUT/'k8-fb-4-1e-05-backtest-risk'
OUTDIR=OUT/'k8-residual-transfer'


def align(x, reference):
    return np.exp(1j*np.angle((x.conj()*reference).sum(-1)))[...,None]


def design(x):
    mu=predict(x,MEAN)
    group,ramp,power=link_features(x)
    scale=np.sqrt(np.maximum(power,1e-35))
    covariates=[]
    for age in (1,2):
        older=x[:,:-age]
        back=predict(older,MEAN)
        err=phase_residual(back,x[:,-age])
        if age==1:
            ratio=(abs(err)**2).sum(-1)/scale**2
            group=group*(len(BOUNDARIES)+1)+np.searchsorted(BOUNDARIES,ratio)
        covariates.append(err*align(back,mu))
    for window,params in [(8,('ar',6,1e-5)),(8,('fb',5,1e-5)),(6,('fb',3,1e-5)),(4,('fb',3,1e-6))]:
        alternative=predict(x[:,-window:],params)
        covariates.append(phase_residual(mu,alternative))
    # Common row phase is retained. The array phase ramp and magnitude are
    # removed before a shared 24-complex-input to four-output local regression.
    inputs=np.stack(covariates,axis=-2)*ramp.conj()[...,None,:]/scale[...,None,None]
    inputs*=np.minimum(1.,2/np.maximum(np.linalg.norm(inputs,axis=-1),1e-30))[...,None]
    return mu,group,ramp,scale,inputs.reshape(*mu.shape[:-1],-1)


def fit(train):
    normal=np.zeros((60,24,24),complex)
    rhs=np.zeros((60,24,4),complex)
    for route in train:
        x=batch(route,K,route.frames)
        mu,g,ramp,scale,X=design(x)
        y=phase_residual(mu,route.h[route.frames])*ramp.conj()/scale[...,None]
        y*=np.minimum(1.,.5/np.maximum(np.linalg.norm(y,axis=-1),1e-35))[...,None]
        for i in np.unique(g):
            mask=(g==i)&(scale>1e-16)
            values=X[mask]
            normal[i]+=values.conj().T @ values
            rhs[i]+=values.conj().T @ y[mask]
    # Regularize smaller buckets towards the parent across backtest errors.
    parent=normal.reshape(10,6,24,24).sum(1)
    parent_y=rhs.reshape(10,6,24,4).sum(1)
    def damp(mat,reg):
        a=mat.diagonal(axis1=-2,axis2=-1).real.mean(-1)
        return np.maximum(a*reg,1e-12)[:,None,None]*np.eye(24)
    prior=np.linalg.solve(parent+damp(parent,.015),parent_y)
    L=damp(normal,.04)
    return np.linalg.solve(normal+L,rhs+L@np.repeat(prior,6,axis=0))


def correction(X,g,coef,ramp,scale):
    out=np.einsum('...i,...ij->...j',X,coef[g])
    out*=np.minimum(1.,.5/np.maximum(np.linalg.norm(out,axis=-1),1e-30))[...,None]
    return out*ramp*scale[...,None]


def fit_risk(train,coef,beta):
    counts=np.zeros(60,int)
    sums=np.zeros((60,4,4),complex)
    for r in train:
        x=batch(r,K,r.frames)
        mu,g,ramp,scale,X=design(x)
        mu+=beta*correction(X,g,coef,ramp,scale)
        err=phase_residual(mu,r.h[r.frames])*ramp.conj()/scale[...,None]
        err*=np.minimum(1.,2/np.maximum(np.linalg.norm(err,axis=-1),1e-30))[...,None]
        for i in np.unique(g):
            vals=err[(g==i)&(scale>1e-16)]
            counts[i]+=len(vals)
            sums[i]+=vals.conj().T@vals
    parent=sums.reshape(10,6,4,4).sum(1)/np.maximum(1,counts.reshape(10,6).sum(1))[:,None,None]
    return (sums+12*np.repeat(parent,6,axis=0))/(counts+12)[:,None,None]


def run(refine=False,measure_fit=False):
    start=perf_counter()
    OUTDIR.mkdir(parents=True,exist_ok=True)
    train=load_routes('train')
    if measure_fit:
        fit_start=perf_counter()
        candidate=fit(train)
        elapsed=perf_counter()-fit_start
        with np.load(OUTDIR/'weights.npz',allow_pickle=False) as arch:
            maxdiff=float(np.max(abs(arch['coef']-candidate)))
        if maxdiff!=0:
            raise AssertionError(f'Coefficient refit differs by {maxdiff}')
        write_json(OUTDIR/'fit-cost.json',dict(protocol_id=PROTOCOL_ID,train_maps=len({r.map_id for r in train}),
              routes=len(train),send_frames=sum(len(r.frames) for r in train),fitted_complex_coefficients=candidate.size,
              wall_seconds=elapsed,device='CPU',scope='training design, target construction and ridge fit; excludes reading RT archive',
              max_coefficient_delta_after_independent_refit=maxdiff))
        print(elapsed,maxdiff,flush=True)
        return
    if refine:
        with np.load(OUTDIR/'weights.npz',allow_pickle=False) as arch:
            coef=arch['coef']
    else:
        coef=fit(train)
        save_npz(OUTDIR/'weights.npz',coef=coef)
    chunks=[]
    base=np.load(PARENT/'dev-posterior.npz')
    ref=reference_beams()
    for r in load_routes('dev'):
        x=batch(r,K,r.frames)
        mu,g,ramp,scale,X=design(x)
        chunks.append(dict(map_id=np.full(len(x),r.map_id),route=np.full(len(x),r.route_id),
                     frame=r.frames,base=mu,delta=correction(X,g,coef,ramp,scale),truth=r.h[r.frames],
                     ref=np.stack([ref[r.map_id,r.route_id,f-1] for f in r.frames]),group=g,ramp=ramp,scale=scale,
                     weights=np.broadcast_to(r.weights,(len(x),8)),noise_w=np.full(len(x),r.noise_w)))
    data={key:np.concatenate([s[key] for s in chunks]) for key in chunks[0]}
    for key in ('map_id','frame','route'):
        np.testing.assert_array_equal(base[key],data[key])
    data['covariance']=base['covariance']
    use=(data['frame']-25)%7==0
    metrics=[]
    for beta in (0.,.25,.5,1.):
        data['mean']=data['base']+beta*data['delta']
        e=[errors(s['base']+beta*s['delta'],s['truth'],s['ref'],s['noise_w'][0]) for s in chunks]
        sample={key:data[key][use] for key in ('map_id','route','frame','mean','truth','weights','noise_w','covariance')}
        sol=parallel_solve(sample,1.,GRID)
        metrics.append(dict(beta=beta,**{key:float(np.mean([row[key] for row in e])) for key in e[0]},
                       **aggregate(sample['map_id'],sample['route'],sol['wsr'])))
    best=max(metrics,key=lambda s:s['mean_wsr_bit_s_hz'])
    if not refine:
        write_json(OUTDIR/'selection.json',dict(protocol_id=PROTOCOL_ID,params=list(MEAN),train_frames=sum(len(r.frames) for r in train),
                        screening_wall_seconds=perf_counter()-start,metrics=metrics,dev_select_frames=int(use.sum()),selected=best['beta']))
    print([(m['beta'],m['interference_plus_noise_db_mae'],m['mean_wsr_bit_s_hz']) for m in metrics],flush=True)
    if not refine:
        return
    beta=best['beta']
    data['mean']=data['base']+beta*data['delta']
    groups=fit_risk(train,coef,beta)
    g,ramp,scale=data['group'],data['ramp'],data['scale']
    data['covariance']=groups[g]*ramp[..., :,None].conj()*ramp[...,None,:]*scale[...,None,None]**2
    keys=('map_id','route','frame','mean','truth','weights','noise_w','covariance')
    data={key:data[key] for key in keys}
    sample={key:value[use] for key,value in data.items()}
    grid=[]
    for gamma in (.015625,.0625,.25,1.):
        sol=parallel_solve(sample,gamma,GRID)
        grid.append(dict(inflation=gamma,**aggregate(sample['map_id'],sample['route'],sol['wsr'])))
    gamma=max(grid,key=lambda s:s['mean_wsr_bit_s_hz'])['inflation']
    save_npz(OUTDIR/'calibration.npz',coef=coef,covariance=groups,inflation=gamma,beta=beta)
    frozen={key:data[key] for key in ('map_id','route','frame','mean','weights','noise_w')}
    save_npz(OUTDIR/'dev-posterior.npz',protocol_id=PROTOCOL_ID,covariance=data['covariance']*gamma,**frozen)
    res=parallel_solve(data,gamma,LARGE)
    score=aggregate(data['map_id'],data['route'],res['wsr'])
    prior=json.loads((PARENT/'summary.json').read_bytes())
    diff=paired_maps([score['map_wsr']],prior['map_wsr'])
    save_npz(OUTDIR/'dev-beams.npz',protocol_id=PROTOCOL_ID,**{key:data[key] for key in ('map_id','route','frame')},**res)
    write_json(OUTDIR/'summary.json',dict(protocol_id=PROTOCOL_ID,k=K,params=['transfer'],budget=LARGE,grid=grid,
             calibration=gamma,beta=beta,paired_vs_fb_risk=diff,seconds=perf_counter()-start,
             dev_frames=len(data['frame']),posterior_sha256=digest(OUTDIR/'dev-posterior.npz'),
             beam_sha256=digest(OUTDIR/'dev-beams.npz'),calibration_sha256=digest(OUTDIR/'calibration.npz'),**score))
    print(score['mean_wsr_bit_s_hz'],diff['ci95'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refine',action='store_true')
    p.add_argument('--measure-fit',action='store_true')
    args=p.parse_args()
    run(args.refine,args.measure_fit)
