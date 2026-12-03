"""Predict synchronous changes from two time factors estimated from the receiver's other seven links."""
import argparse
import os
from pathlib import Path
from time import perf_counter
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import save_npz,write_json
from .v3_beam_joint_bank import source
from .v4_motion import norm,unit,tangent,change_center
from .v4_motion_study import OUT,load,train,correction,diagnostics


def series(history):
    rows=history.transpose(0,2,3,1,4).astype(complex)
    mag=norm(rows)[...,0];ref=mag.max(-1,keepdims=True).clip(1e-16)
    z=unit(rows);dot=(z[...,1:,:]*z[...,:-1,:].conj()).sum(-1)
    spatial=(z[...,1:]*z[...,:-1].conj()).sum(-1)
    slope=spatial[...,1:]*spatial[...,:-1].conj()
    angle=np.angle(slope)/np.pi
    features=np.stack([dot.real,dot.imag,np.sqrt(np.maximum(1-np.minimum(1,abs(dot))**2,0)),
          np.diff(np.log(.05+mag/ref),axis=-1),angle,np.diff(abs(spatial),axis=-1)],axis=-1)
    return features


def receiver_subspace(hist):
    values=series(hist);ix=np.arange(8);others=np.stack([ix[ix!=target] for target in ix]);parts={'matched':[],'scrambled':[]};locals_=[]
    for window in (9,17,23):
        recent=values[...,-window:,:];target_mu=recent.mean(-2,keepdims=True)
        # Noisy weak links receive a floor before their fluctuations are standardized.
        scale=np.sqrt(np.mean((recent-target_mu)**2,-2,keepdims=True)+.003**2)
        z=(recent-target_mu)/scale
        other=z[:,:,others].swapaxes(3,4).reshape(len(z),8,8,window,-1)
        gram=(other@other.swapaxes(-1,-2))/other.shape[-1]
        eigen,modes=np.linalg.eigh(gram);modes=modes[...,-2:]
        own_vel=recent[...,-1,:]-recent[...,-2,:]
        locals_.append(np.concatenate([recent[...,-1,:],target_mu[...,0,:],scale[...,0,:],own_vel],-1))
        for name in parts:
            e,m=(eigen,modes) if name=='matched' else (np.roll(eigen,(3,3),(1,2)),np.roll(modes,(3,3),(1,2)))
            # Least-squares fit of the query's own history to modes computed without the query.
            # All projected features are invariant to SVD signs or rotations of the two leading modes.
            fit=m@(m.swapaxes(-1,-2)@z)
            vel=fit[...,-1,:]-fit[...,-2,:];older=(fit[...,-2,:]-fit[...,-4,:])*.5
            reliability=np.mean(fit**2,axis=-2)
            residual=z[...,-1,:]-fit[...,-1,:]
            frac=e[...,-2:]/e.clip(0).sum(-1,keepdims=True).clip(1e-10)
            parts[name].append(np.concatenate([fit[...,-1,:],vel,vel-older,reliability,residual,frac],-1))
    return tuple(np.concatenate(a,axis=-1).astype('f') for a in (locals_,parts['matched'],parts['scrambled']))


def prepare(split):
    t=perf_counter();d=load(split,0);x,ids,_,_=source(0,split);lookup={tuple(k):i for i,k in enumerate(ids)}
    take=np.asarray([lookup[tuple(k)] for k in d['ids']]);np.testing.assert_array_equal(ids[take],d['ids']);parts=[[],[],[]]
    for i in range(0,len(take),8):
        for row,a in zip(parts,receiver_subspace(x[take[i:i+8]]),strict=True):row.append(a)
    dest=OUT/'synchronous';dest.mkdir(parents=True,exist_ok=True)
    save_npz(dest/f'{split}.npz',ids=d['ids'],local=np.concatenate(parts[0]),matched=np.concatenate(parts[1]),scrambled=np.concatenate(parts[2]))
    write_json(dest/f'{split}.json',dict(seconds=perf_counter()-t,frames=len(take),source_sha256=file_digest(Path(__file__))))
    print(split,len(take),flush=True)


def attach(d,z,mode):
    result=dict(d);np.testing.assert_array_equal(d['ids'],z['ids'])
    result['local']=np.concatenate([d['local'],z['local']],-1);result['context']=z['scrambled' if mode=='scrambled' else 'matched']
    return result


def fit(seed,epochs):
    dest=OUT/'synchronous';out=dest/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True);t=perf_counter();d=load('train',0);dev=load('dev',seed)
    with np.load(dest/'train.npz') as f:tr={k:f[k] for k in f.files}
    with np.load(dest/'dev.npz') as f:de={k:f[k] for k in f.files}
    left=np.isin(d['ids'][:,0],np.unique(d['ids'][:,0])[::4]);allrows=np.ones(len(left),bool)
    means={'base':dev['center']};reports={}
    for mode in ('local','matched','scrambled'):
        train_data=attach(d,tr,mode);test=attach(dev,de,mode);held={k:v[left] for k,v in train_data.items()};choice='local' if mode=='local' else 'shared'
        both=np.concatenate([train_data['local'],train_data['context']],-1)
        loc=both[~left].mean((0,1,2));std=both[~left].std((0,1,2)).clip(.02)
        net,_=train(train_data,~left,choice,seed,loc,std,epochs);pred=correction(held,net,choice,loc,std)
        scores={s:diagnostics(held,change_center(held['center'],held['step'],pred*s))['strongest']['mean_wsr_bit_s_hz'] for s in (0.,.125,.25,.5,1.)};shrink=min(scores,key=scores.get)
        loc=both.mean((0,1,2));std=both.std((0,1,2)).clip(.02)
        net,curve=train(train_data,allrows,choice,seed,loc,std,epochs);torch.save(net.state_dict(),out/f'{mode}.pt')
        save_npz(out/f'{mode}-normalization.npz',loc=loc,scale=std)
        for view in (['matched','scrambled'] if mode=='matched' else [mode]):
            test=attach(dev,de,view);pred=correction(test,net,choice,loc,std)
            means[mode if view==mode else 'matched-applied-scrambled']=change_center(test['center'],test['step'],pred*shrink)
        reports[mode]=dict(train_shrink=shrink,train_map_validation=scores,training_curve=curve,checkpoint_sha256=file_digest(out/f'{mode}.pt'))
    diagnostic={k:diagnostics(dev,v) for k,v in means.items()}
    save_npz(out/'dev-centers.npz',ids=dev['ids'],**means)
    write_json(out/'fit.json',dict(seed=seed,epochs=epochs,seconds=perf_counter()-t,models=reports,diagnostics=diagnostic,
        note='The matched and scrambled leave-one-out subspaces differ only in the other receiver row; target observations are unchanged and fit to either subspace.'))
    print(seed,{k:v['strongest']['mean_wsr_bit_s_hz'] for k,v in diagnostic.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train-data','dev-data','fit'));p.add_argument('--seed',type=int,default=0);p.add_argument('--epochs',type=int,default=12);a=p.parse_args()
    if a.action=='fit':fit(a.seed,a.epochs)
    else:prepare(a.action.split('-')[0])
