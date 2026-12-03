"""Train matched shared-motion and local ablations and score causal four-port forecasts."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.statistics import paired_maps
from .propagator_study import OUT as PRIOR,apply,reg_data,directional_loss
from .v3_beam_joint_bank import source
from .v4_motion import MotionNet,align,change_center,describe,norm,shuffled,tangent,unit

OUT=ROOT/'results/optimization-v4/motion'
MODES=('local','shared','shuffled')


def prepare(split,seed):
    start=perf_counter();OUT.mkdir(exist_ok=True,parents=True)
    with np.load(PRIOR/f'{split}.npz') as z:d={k:z[k] for k in z.files}
    name=json.loads((PRIOR/'fit.json').read_bytes())['selected']
    if split=='train':
        if seed!=0:raise ValueError('Common train panel is seeded at prior 0')
        col,_,g=reg_data(d)
        with np.load(PRIOR/'fit.npz') as z:mean=apply(d,col,g,z[name+'_col'],z[name+'_coef'])
    else:
        folder=PRIOR if seed==0 else PRIOR/f'seed-{seed}'
        with np.load(folder/'dev-centers.npz') as z:
            np.testing.assert_array_equal(d['ids'],z['ids']);mean=z[name]
    x,ids,_,_=source(seed,split);lookup={tuple(k):i for i,k in enumerate(ids)}
    index=np.asarray([lookup[tuple(k)] for k in d['ids']]);np.testing.assert_array_equal(ids[index],d['ids'])
    rows={k:[] for k in ('local','context','basis','step','top')}
    for off in range(0,len(index),16):
        ix=index[off:off+16];slice_=slice(off,off+len(ix))
        row=describe(x[ix],mean[slice_])
        for k,field in zip(rows,row,strict=True):rows[k].append(field)
    rows={k:np.concatenate(a) for k,a in rows.items()}
    y=tangent(align(unit(d['truth']),unit(mean)),unit(mean))/rows['step'][...,None]
    valid=(norm(d['truth'])[...,0]>1e-9)&(norm(mean)[...,0]>1e-9)
    dest=OUT/f'{split}-{seed}.npz'
    save_npz(dest,ids=d['ids'],center=mean,truth=d['truth'],target=y.astype('F'),valid=valid,**rows)
    write_json(OUT/f'{split}-{seed}.json',dict(seed=seed,split=split,frames=len(index),maps=len(np.unique(d['ids'][:,0])),
        seconds=perf_counter()-start,source_sha256=file_digest(Path(__file__).with_name('v4_motion.py')),
        data_sha256=file_digest(dest),supervision='Next-frame CSI is used for targets and retrospective scoring only.'))
    print(split,seed,len(index),flush=True)


def load(split,seed):
    with np.load(OUT/f'{split}-{seed}.npz') as z:return {k:z[k] for k in z.files}


def xdata(d,mode,loc,scale):
    c=d['context'] if mode=='shared' else shuffled(d['context']) if mode=='shuffled' else np.broadcast_to(loc[-d['context'].shape[-1]:],d['context'].shape)
    return ((np.concatenate([d['local'],c],-1)-loc)/scale).clip(-6,6).astype('f')


def importance(d):
    top=np.arange(8)[None,None,:]==d['top'][...,None]
    return ((.4+4*top+.25*np.eye(8)[None])*d['valid']).astype('f')


def train(d,mask,mode,seed,loc,scale,epochs):
    torch.manual_seed(seed);torch.set_num_threads(1)
    model=MotionNet(d['local'].shape[-1],d['context'].shape[-1],d['basis'].shape[-2]);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.003)
    to=lambda a:torch.from_numpy(np.ascontiguousarray(a[mask].reshape(-1,*a.shape[3:])))
    x,b,y,w=(to(a) for a in (xdata(d,mode,loc,scale),d['basis'],d['target'],importance(d)))
    use=torch.nonzero(w>0).flatten();curve=[]
    for epoch in range(epochs):
        if epoch==epochs//2:opt.param_groups[0]['lr']*=.4
        losses=[]
        for it in use[torch.randperm(len(use))].split(1024):
            pred=model(x[it],b[it]);size=torch.sqrt((abs(pred-y[it])**2).sum(-1)+.04)
            loss=((size+.04*(abs(pred)**2).sum(-1))*w[it]).sum()/w[it].sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
        curve.append(float(np.mean(losses)))
    return model,curve


@torch.inference_mode()
def correction(d,model,mode,loc,scale):
    x=xdata(d,mode,loc,scale);basis=d['basis'];shape=basis.shape
    x=torch.from_numpy(x.reshape(-1,x.shape[-1]));b=torch.from_numpy(basis.reshape(-1,*shape[-2:]))
    return torch.cat([model(a,bb) for a,bb in zip(x.split(4096),b.split(4096))]).numpy().reshape(*shape[:3],4)


def diagnostics(d,mean):
    cross=~np.eye(8,dtype=bool)[None];top=np.arange(8)[None,None,:]==d['top'][...,None]
    loss=directional_loss(mean,d['truth']);ids=d['ids'];out={}
    for k,sel in [('strongest',top),('cross',cross),('direct',~cross)]:
        keep=sel & d['valid'];frame=(loss*keep).sum((1,2))/np.maximum(keep.sum((1,2)),1)
        out[k]=aggregate(ids[:,0],ids[:,1],frame)
    return out


def fit(seed,epochs):
    started=perf_counter();d=load('train',0);dev=load('dev',seed);maps=np.unique(d['ids'][:,0]);val=np.isin(d['ids'][:,0],maps[::4]);all_rows=np.ones(len(val),bool)
    held={k:a[val] for k,a in d.items()};dest=OUT/f'seed-{seed}';dest.mkdir(parents=True,exist_ok=True)
    panel=np.concatenate([d['local'],d['context']],-1);normal=lambda ix:(panel[ix].mean((0,1,2)),panel[ix].std((0,1,2)).clip(.02))
    fold_loc,fold_scale=normal(~val);loc,scale=normal(all_rows);means={'base':dev['center']};report={};save_npz(dest/'normalization.npz',loc=loc,scale=scale)
    for mode in MODES:
        t=perf_counter();model,curve=train(d,~val,mode,seed,fold_loc,fold_scale,epochs)
        out=correction(held,model,mode,fold_loc,fold_scale)
        choices=(0.,.125,.25,.5,1.)
        scores={s:diagnostics(held,change_center(held['center'],held['step'],s*out))['strongest']['mean_wsr_bit_s_hz'] for s in choices}
        shrink=min(choices,key=scores.get)
        model,curve=train(d,all_rows,mode,seed,loc,scale,epochs);model.eval();torch.save(model.state_dict(),dest/f'{mode}.pt')
        for inference in ([mode,'shuffled','local'] if mode=='shared' else [mode]):
            tag=mode if inference==mode else f'{mode}-applied-{inference}'
            c=correction(dev,model,inference,loc,scale)
            means[tag]=change_center(dev['center'],dev['step'],shrink*c)
            if mode=='shared' and inference=='shared':means['shared-unshrunk']=change_center(dev['center'],dev['step'],c)
        report[mode]=dict(shrink=shrink,train_map_validation=scores,final_training_curve=curve,
            seconds=perf_counter()-t,checkpoint_sha256=file_digest(dest/f'{mode}.pt'),parameters=sum(p.numel() for p in model.parameters()))
        print(seed,mode,shrink,flush=True)
    sums={k:diagnostics(dev,v) for k,v in means.items()};save_npz(dest/'dev-centers.npz',ids=dev['ids'],**means)
    write_json(dest/'fit.json',dict(seed=seed,epochs=epochs,frames=len(d['ids']),models=report,diagnostics=sums,seconds=perf_counter()-started,
        fit='120 train maps fit/40 train maps select amplitude on strongest link chordal error, then refit on all 160; identical architecture, sampling and fitting budget.',
        progess_rule='Require shared receiver context to improve strongest cross-link chordal loss over local/shuffled and real same-budget WMMSE across seeds.'))
    print(seed,{k:v['strongest']['mean_wsr_bit_s_hz'] for k,v in sums.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('train-data','dev-data','fit'));p.add_argument('--seed',type=int,default=0,choices=(0,1,2));p.add_argument('--epochs',type=int,default=12);a=p.parse_args()
    if a.action=='fit':fit(a.seed,a.epochs)
    else:prepare(a.action.split('-')[0],a.seed)
