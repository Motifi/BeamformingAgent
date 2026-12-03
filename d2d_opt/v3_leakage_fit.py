"""Fit spatial propagation coefficients on counterfactual powers around strong training beams."""
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .propagator_study import OUT as PROP,reg_data
from .v3_direction_eval import objective
from .v3_scenarios import OUT as SCENARIOS

OUT=PROP.parent/'leakage-fit'
PORTS=np.arange(8)


def tensor(x):
    dtype=torch.complex64 if np.iscomplexobj(x) else torch.float32
    return torch.as_tensor(np.ascontiguousarray(x),dtype=dtype,device='cuda')


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)


def proposal_directions(anchor,center,rng):
    beams=[anchor]
    # Small feasible deviations around the strong causal anchor. Use both directed null shifts and independent tangents.
    cross=np.linalg.norm(center,axis=-1);cross[:,PORTS,PORTS]=0
    strongest=np.argsort(-cross,axis=1)
    for k in range(24):
        if k%2==0:
            rr=strongest[:,(k//2)%4,:]
            direction=center[np.arange(len(anchor))[:,None],rr,PORTS[None]].conj()
        else:direction=rng.normal(size=anchor.shape)+1j*rng.normal(size=anchor.shape)
        d=normalized(direction-anchor*(direction*anchor.conj()).sum(-1,keepdims=True))
        phase=np.exp(1j*rng.uniform(-np.pi,np.pi,(*anchor.shape[:2],1)))
        step=np.clip((1+cross.max(axis=1))**-.65,.008,.16)*(.35,1.,2.)[k%3]
        beams.append(normalized(anchor+phase*d*step[...,None]))
    return np.stack(beams,axis=1)


def train(seed):
    started=perf_counter();path=PROP/'train.npz'
    with np.load(path) as z:tr={k:z[k] for k in z}
    a,_,g=reg_data(tr);m=tr['center'];scale=tr['scale'];y=tr['truth'];ids=tr['ids']
    root=PROP.parent/'beam/joint40/seed-0/train'
    orig=np.load(root/'ids.npy');lookup={tuple(v):i for i,v in enumerate(orig)};ix=np.array([lookup[tuple(row)] for row in ids])
    if not np.load(root/'valid.npy',mmap_mode='r')[ix].all():raise ValueError('Missing training beams')
    anchor=normalized(np.load(root/'anchor.npy',mmap_mode='r')[ix]);err=np.load(root/'innov.npy',mmap_mode='r')[ix]
    w=proposal_directions(anchor,m,np.random.default_rng(20717))
    proj=lambda chan:np.einsum('b...rtp,bctp->bc...rt',chan,w,optimize=True)
    base=tensor(proj(m));future=tensor(proj(y));scenarios=tensor(proj(err))
    basis=tensor(np.einsum('brtkp,bctp->bcrtk',a*scale[...,None,None],w,optimize=True));weight=tensor(tr['weights']);group=torch.as_tensor(g,device='cuda')
    target_power=torch.log1p(future.abs().square());eye=torch.eye(8,device='cuda',dtype=torch.bool)
    def rate(power):
        signal=power.diagonal(dim1=-2,dim2=-1);leak=power.masked_fill(eye,0).sum(-1)
        return torch.log1p(signal/(1+leak))/np.log(2.)
    target_rates=rate(future.abs().square());maps=np.unique(ids[:,0]);valid=np.isin(ids[:,0],maps[::4])
    def fit(train_mask):
        # Shared and regime-specific coefficients are constrained to finite displacements.
        torch.manual_seed(seed);rng=np.random.default_rng(33801+seed)
        co=torch.nn.Parameter(torch.zeros((50,4),device='cuda'));shared=torch.nn.Parameter(torch.zeros(4,device='cuda'))
        opt=torch.optim.AdamW([co,shared],lr=.015,weight_decay=.01);indices=np.flatnonzero(train_mask)
        curve=[];steps=768;n=20;order=np.concatenate([rng.permutation(indices) for _ in range(steps*n//len(indices)+1)])
        for k in range(steps):
            j=order[k*n:(k+1)*n];coeff=1.5*torch.tanh(shared+co[group[j]])
            shift=(basis[j]*coeff[:,None]).sum(-1)
            power=(base[j][:,:,None]+shift[:,:,None]+scenarios[j]).abs().square()
            predicted=rate(power).mean(2);diff=predicted-target_rates[j]
            wdiff=(diff*weight[j,None]).sum(-1);contrast=wdiff-wdiff[:,:1]
            absolute=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.5)
            relative=F.smooth_l1_loss(contrast,torch.zeros_like(contrast),beta=.35)
            link=(torch.log1p(power).mean(2)-target_power[j]).masked_fill(eye,0)
            loss=absolute+.6*relative+.22*F.smooth_l1_loss(link,torch.zeros_like(link),beta=.3)+.025*co.square().mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([co,shared],2.);opt.step()
            if (k+1)%128==0:curve.append([k+1,float(loss.detach()),float(relative.detach())])
        return (1.5*torch.tanh(shared+co)).detach().cpu().numpy(),curve
    c0,_=fit(~valid);coeff,curve=fit(np.ones(len(ids),bool))
    def validation(c):
        j=np.flatnonzero(valid);pred=(basis[j]*tensor(c[g[j]])[:,None]).sum(-1)
        p=(base[j][:,:,None]+pred[:,:,None]+scenarios[j]).abs().square();r=rate(p).mean(2)
        chosen=(r*weight[j,None]).sum(-1).argmax(-1)
        real=(target_rates[j]*weight[j,None]).sum(-1)
        return float(real[torch.arange(len(j),device='cuda'),chosen].mean())
    comparison=[validation(c) for c in (np.zeros_like(coeff),c0)]
    folder=OUT/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True);save_npz(folder/'coeff.npz',coef=coeff)
    write_json(folder/'fit.json',dict(seed=seed,unique_frames=len(ids),training_maps=len(maps),fold_maps=len(maps[::4]),steps=768,batch=20,
        candidates=w.shape[1],curve=curve,seconds=perf_counter()-started,internal_original_and_fit=comparison))
    return coeff


def evaluate(seed,co):
    with np.load(PROP/'dev.npz') as z:d={k:z[k] for k in ('ids','center','basis','scale','group')}
    ref=d['center'];mag=np.linalg.norm(ref,axis=-1);sc=d['scale'].clip(1e-9)
    u=ref/np.maximum(mag[...,None],1e-15);over=(d['basis'].conj()*ref[...,None,:]).sum(-1,keepdims=True)
    phase=np.divide(over,abs(over),out=np.ones_like(over),where=abs(over)>0)
    a=d['basis']*phase-ref[...,None,:];a=(a-(a*u[...,None,:].conj()).sum(-1,keepdims=True)*u[...,None,:])/sc[...,None,None]
    a*=np.minimum(1,5/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9))
    g=(np.rint(d['group']*4).astype(int)+5*np.eye(8,dtype=int)[None])*5+np.searchsorted([.002,.006,.02,.08],sc/np.maximum(mag,1e-9))
    shift=(a*co[g][...,None]).sum(-2)*d['scale'][...,None]
    # Spatial basis was estimated in the seed-0 gauge. Align to the other posterior mean before application.
    with np.load(SCENARIOS.parent/f'doppler/scenario-control/seed-{seed}/posterior.npz') as z:
        ids=z['ids'];samples=z['samples'][:,1::2];weights=z['weights']
    np.testing.assert_array_equal(d['ids'],ids);center=samples.mean(1)
    overlap=(d['center'].conj()*center).sum(-1,keepdims=True)
    shift*=np.divide(overlap,abs(overlap),out=np.ones_like(overlap),where=abs(overlap)>0)
    with np.load(SCENARIOS.parent/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);bank=z['beam']
    offset=0;values={};issued={}
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,6):
            sl=slice(offset,offset+len(fs));offset=sl.stop;w=weights[sl]
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs]);unit=bank[sl]/np.sqrt(TX_POWER)
            for name,k in [('original',0.),('fit',1.)]:
                choice=objective(samples[sl]+k*shift[sl,None],w)[0].evaluate(unit,False).argmax(1)
                b=bank[sl][np.arange(len(fs)),choice];issued.setdefault(name,[]).append(b)
                values.setdefault(name,[]).append(score_physical(r.h[fs],b,r.weights,r.noise_w)[1])
    assert offset==len(ids)==624
    folder=OUT/f'seed-{seed}';rows={k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    for k,w in issued.items():save_npz(folder/f'{k}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],wsr=np.concatenate(values[k]),beam=np.concatenate(w))
    result=paired_maps([rows['fit']['map_wsr']],rows['original']['map_wsr'])
    write_json(folder/'development.json',dict(seed=seed,frames=offset,rows=rows,paired=result));print(seed,result,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    for s in parser.parse_args().seeds:evaluate(s,train(s))
