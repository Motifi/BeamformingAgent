"""A CPU residual network for phase-equivariant next-frame four-port direction."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from .predict_study import (GRID,LARGE,PROTOCOL_ID,ROOT,aggregate,batch,errors,load_routes,
                            paired_maps,parallel_solve,reference_beams,save_npz,write_json,digest)
from .predict_transfer import OUTDIR as LINEAR,design,correction
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


OUT=ROOT/'results/optimization-v2/learned-posterior/k8-nonlinear'


def seed_folder(seed):
    return OUT if seed==0 else OUT.parent/f'k8-nonlinear-seed{seed}'


def unit_phase(z):
    return np.exp(1j*np.angle(z))


def ri(z):
    return np.stack([z.real,z.imag],axis=-1).reshape(*z.shape[:3],-1)


def features(history,cal):
    base,g,ramp,scale,X=design(history)
    mu=base+cal['beta']*correction(X,g,cal['coef'],ramp,scale)
    flat=mu*ramp.conj()/scale[...,None]
    anchor=np.take_along_axis(flat,abs(flat).argmax(-1)[...,None],axis=-1)
    phase=unit_phase(anchor)
    frame=ramp*phase
    center=flat*phase.conj()
    local=X*phase.conj()
    residual_scale=np.sqrt((abs(local)**2).sum(-1)/6).clip(.002,.6)
    x=history.transpose(0,2,3,1,4).astype(np.complex128)/scale[...,None,None]
    # De-rotate a linear temporal phase, then anchor every port to the same
    # reference. Differences between the four port directions are preserved.
    omega=unit_phase((x[...,1:,:]*x[...,:-1,:].conj()).sum(axis=(-1,-2)))
    derot=omega[...,None]**np.arange(8,0,-1)
    canonical=x*derot[...,None]*frame.conj()[...,None,:]
    hnorm=np.linalg.norm(center,axis=-1,keepdims=True)
    direction=center/np.maximum(hnorm,1e-35)
    normX=local/residual_scale[...,None]
    direct=(g//6>=5).astype(float)[...,None]
    scalar=np.concatenate([np.log(residual_scale)[...,None]/5,hnorm,direct,((g//6)%5)[...,None]/4,
                          (g%6)[...,None]/5,omega.real[...,None],omega.imag[...,None]],axis=-1)
    vals=np.concatenate([ri(canonical),ri(center),np.arcsinh(ri(normX)),scalar],axis=-1).astype(np.float32)
    return vals,mu,frame,scale,residual_scale,direction


class DirectionNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,8))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self,x):
        return self.layers(x)


def tangent(delta,direction):
    return delta-direction*(delta*direction.conj()).sum(-1,keepdims=True)


def prepared(train,cal):
    all_x=[];all_y=[];all_dir=[]
    for r in train:
        x=batch(r,8,r.frames)
        f,mu,frame,scale,rho,d=features(x,cal)
        truth=r.h[r.frames].astype(np.complex128)
        aligned=truth*unit_phase((truth.conj()*mu).sum(-1))[...,None]
        nmu=np.linalg.norm(mu,axis=-1);ny=np.linalg.norm(aligned,axis=-1)
        ideal=aligned*(nmu/np.maximum(ny,1e-35))[...,None]
        y=tangent((ideal-mu)*frame.conj()/(rho*scale)[...,None],d)
        valid=(nmu>1e-15)&(ny>1e-15)
        all_x.append(f[valid]);all_y.append(ri(y)[valid].astype(np.float32));all_dir.append(d[valid].astype(np.complex64))
    return tuple(torch.from_numpy(np.concatenate(v)) for v in (all_x,all_y,all_dir))


@torch.inference_mode()
def apply(values,net,beta):
    f,mu,frame,scale,rho,d=values
    y=net(torch.from_numpy(f.reshape(-1,f.shape[-1]))).numpy().reshape(*mu.shape,2)
    delta=tangent(y[...,0]+1j*y[...,1],d)
    delta*=np.minimum(1.,4/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-30))
    new=mu+beta*delta*frame*(rho*scale)[...,None]
    return new*(np.linalg.norm(mu,axis=-1)/np.maximum(np.linalg.norm(new,axis=-1),1e-35))[...,None]


def load_predictor(folder=None,seed=0):
    """Return a CPU-only callable taking raw or commonly scaled complex [B,8,R,T,P]."""
    folder=seed_folder(seed) if folder is None else folder
    cfg=json.loads((folder/'fit.json').read_bytes())
    if digest(folder/'net.pt')!=cfg['net_sha256']:raise ValueError('Changed nonlinear posterior weights')
    with np.load(LINEAR/'calibration.npz') as z: cal={k:z[k] for k in z.files}
    if digest(LINEAR/'calibration.npz')!=cfg['linear_calibration_sha256']:
        raise ValueError('Changed causal linear baseline')
    net=DirectionNet(cfg['features']);net.load_state_dict(torch.load(folder/'net.pt',weights_only=True,map_location='cpu'));net.eval()
    return lambda x:apply(features(x,cal),net,cfg['beta'])


def train(epochs,seed,folder,fixed):
    start=perf_counter();folder.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(seed)
    with np.load(LINEAR/'calibration.npz') as z:cal={k:z[k] for k in z.files}
    x,y,d=prepared(load_routes('train'),cal)
    data_seconds=perf_counter()-start
    net=DirectionNet(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    dev=load_routes('dev');reference=reference_beams();parts=[]
    for r in dev:
        f=features(batch(r,8,r.frames),cal)
        beam=np.stack([reference[r.map_id,r.route_id,i-1] for i in r.frames]);parts.append((r,f,beam))
    def diagnostics(beta):
        rows=[errors(apply(f,net,beta) if beta else f[1],r.h[r.frames],w,r.noise_w) for r,f,w in parts]
        return {k:float(np.mean([row[k] for row in rows])) for k in rows[0]}
    with np.load(LINEAR/'dev-posterior.npz') as z:panel={k:z[k] for k in z.files if k!='protocol_id'}
    panel['truth']=np.concatenate([r.h[r.frames] for r in dev]);keep=(panel['frame']-25)%7==0
    def quick_wsr():
        sample={key:a[keep] for key,a in panel.items()}
        vals=parallel_solve(sample,1.,GRID)['wsr']
        return aggregate(sample['map_id'],sample['route'],vals)['mean_wsr_bit_s_hz']
    curve=[];best=None;best_score=-np.inf
    for ep in range(epochs+1):
        if ep:
            net.train()
            epoch_loss=[]
            for indices in torch.randperm(len(x)).split(2048):
                pred=torch.view_as_complex(net(x[indices]).reshape(-1,4,2).contiguous())
                direction=d[indices];pred=pred-direction*(pred*direction.conj()).sum(-1,keepdim=True)
                target=y[indices]
                loss=F.smooth_l1_loss(torch.view_as_real(pred).flatten(-2),target,beta=.25)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();epoch_loss.append(loss.item())
            if ep==epochs//2:
                for group in opt.param_groups:group['lr']*=.4
        if ep in {0,1,4,8,epochs}:
            net.eval()
            for beta in ((0.,) if ep==0 else (.5,1.)):
                metrics=diagnostics(beta)
                panel['mean']=np.concatenate([apply(f,net,beta) if beta else f[1] for r,f,w in parts])
                wsr=quick_wsr()
                row=dict(epoch=ep,beta=beta,screen_wsr=wsr,seconds=perf_counter()-start,**metrics)
                if ep:row['training_loss']=float(np.mean(epoch_loss))
                curve.append(row)
                eligible=not fixed or (ep==epochs and beta==1.)
                if eligible and wsr>best_score:
                    best_score=wsr;best=row;torch.save(net.state_dict(),folder/'net.pt')
                print(ep,beta,wsr,metrics['interference_plus_noise_db_mae'],flush=True)
            write_json(folder/'curve.json',dict(curve=curve,selected=best))
    sources=['predict_nonlinear.py','predict_transfer.py','predict_doppler.py','predict_risk.py','predict_study.py']
    write_json(folder/'fit.json',dict(protocol=PROTOCOL_ID,k=8,seed=seed,train_frames=12480,train_maps=160,eligible_train_links=len(x),
          epochs=epochs,features=x.shape[1],parameters=sum(p.numel() for p in net.parameters()),training_device='CPU',
          covered_link_draws=len(x)*epochs,batch_links=2048,optimizer='AdamW, lr .001, weight_decay .001, lr x.4 halfway',
          selection='fixed 12-epoch, unit-strength seed-0 configuration' if fixed else '96-frame development WSR across recorded epochs and strengths',
          source_sha256={name:digest(Path(__file__).parent/name) for name in sources},
          data_seconds=data_seconds,total_seconds=perf_counter()-start,grid_frames=int(keep.sum()),grid=GRID,
          linear_calibration_sha256=digest(LINEAR/'calibration.npz'),net_sha256=digest(folder/'net.pt'),**best))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,choices=(0,1,2),default=0);p.add_argument('--fixed',action='store_true')
    p.add_argument('--verify-seed0',action='store_true')
    a=p.parse_args();folder=seed_folder(a.seed)
    if a.verify_seed0:
        if a.seed!=0:raise ValueError('Refit verification is for the original seed 0')
        folder=OUT.parent/'k8-nonlinear-seed0-refit'
    train(a.epochs,a.seed,folder,a.fixed)
    if a.verify_seed0:
        weights=torch.load(OUT/'net.pt',weights_only=True,map_location='cpu'); repeated=torch.load(folder/'net.pt',weights_only=True,map_location='cpu')
        delta=max((weights[key]-repeated[key]).abs().max().item() for key in weights)
        write_json(folder/'refit.json',dict(max_parameter_delta=delta,first= digest(OUT/'net.pt'),refitted=digest(folder/'net.pt')))
