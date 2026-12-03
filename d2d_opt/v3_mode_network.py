"""Learn one-step four-port directions in the history's orthogonal spatial basis."""
import argparse
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_history.baseline import batch,save_npz,write_json
from d2d_history.data import load_routes
from d2d_beamforming.simulation import ROOT
from .predict_doppler import multiscale
from .v3_spatial_modes import _forecast_modes,phase_align


OUT=ROOT/'results/optimization-v3/mode-network'


def components(x):
    """Derive the local four-dimensional basis and demodulate each component from history only."""
    if x.shape[1:]!=(24,8,8,4) or not np.iscomplexobj(x):
        raise ValueError('Expected chronological full 24-frame complex CSI')
    h=x.astype(complex).transpose(0,2,3,1,4)
    _,basis=np.linalg.eigh(h.conj().swapaxes(-1,-2)@h)
    basis=basis[...,::-1]
    modes=(h@basis).swapaxes(-1,-2)
    rms=np.sqrt((abs(modes)**2).mean(-1)).clip(1e-22)
    rotation=np.angle((modes[...,1:]*modes[...,:-1].conj()).sum(-1))
    peak=18+np.argmax(abs(modes[...,-6:]),axis=-1)
    anchor=np.take_along_axis(modes,peak[...,None],axis=-1)[...,0]
    scale=rms*np.exp(1j*(np.angle(anchor)+rotation*(24-peak)))
    canonical=modes/scale[...,None]*np.exp(-1j*rotation[...,None]*np.arange(-24,0))
    base=multiscale(x,2.,1e-5)
    base_modes=(base[...,None,:]@basis)[...,0,:]/scale
    estimates=[];backtests=[];prev=[]
    for width,order in ((6,2),(10,3),(16,5),(22,7)):
        estimates.append(_forecast_modes(modes[...,-width:],order)/scale)
        back=_forecast_modes(modes[...,-width-1:-1],order)
        previous=_forecast_modes(modes[...,-width-2:-2],order)
        backtests.append((modes[...,-1]-back)/scale*np.exp(1j*rotation))
        prev.append((modes[...,-2]-previous)/scale*np.exp(2j*rotation))
    estimates=np.stack(estimates,-1)
    backtests=np.stack(backtests,-1);prev=np.stack(prev,-1)
    error=(2*abs(backtests)**2+abs(prev)**2)/3
    coeff=1/(1e-4+error);coeff/=coeff.sum(-1,keepdims=True)
    weighted=(estimates*coeff).sum(-1)
    scatter=np.sqrt((coeff*error).sum(-1))+.35*abs(weighted-base_modes)
    step=np.clip(scatter,.015,2.)
    complex_features=np.concatenate([canonical,base_modes[...,None],weighted[...,None],estimates,backtests,prev],axis=-1)
    real=np.stack([np.log(np.maximum(rms/rms[...,:1],1e-8)),np.log(step),
                   np.sin(rotation),np.cos(rotation),np.abs(canonical).std(-1)],axis=-1)
    feat=np.concatenate([complex_features.real,complex_features.imag,real],axis=-1).clip(-12,12)
    active=(rms>rms[...,:1]*1e-5)&(rms[...,:1]>1e-21)
    return feat.astype(np.float16),base,basis,scale*step,active


class ModeNet(nn.Module):
    """Permutation-equivariant receiver and transmitter context over spatial-mode encodings."""
    def __init__(self,width,context=True):
        super().__init__()
        self.context=context
        self.mode=nn.Sequential(nn.Linear(width,80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,36),nn.SiLU())
        self.link=nn.Sequential(nn.Linear(4*36,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32))
        self.output=nn.Sequential(nn.Linear(36+3*32,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,x):
        code=self.mode(x.float())
        link=self.link(code.flatten(-2))
        rx=link.mean(2,keepdim=True).expand_as(link) if self.context else torch.zeros_like(link)
        tx=link.mean(1,keepdim=True).expand_as(link) if self.context else torch.zeros_like(link)
        conditions=torch.cat([link,rx,tx],-1).unsqueeze(-2).expand(*code.shape[:-1],96)
        output=self.output(torch.cat([code,conditions],-1))
        return 5*torch.tanh(output/5)


def prepare(stride):
    started=perf_counter()
    folder=OUT/f'train-s{stride}';folder.mkdir(parents=True,exist_ok=True)
    count=0
    for r in load_routes('train'):
        fs=r.frames[::stride]
        feat,base,basis,scale,active=components(batch(r,24,fs))
        # Common phase and magnitude of each target row are removed for the direction loss.
        target=phase_align(r.h[fs].astype(complex),base)
        length=np.linalg.norm(target,axis=-1,keepdims=True)
        target*=np.linalg.norm(base,axis=-1,keepdims=True)/np.maximum(length,1e-28)
        delta=(((target-base)[...,None,:]@basis)[...,0,:]/scale)
        y=np.stack([delta.real,delta.imag],-1).clip(-10,10).astype(np.float16)
        save_npz(folder/f'{r.map_id}-{r.route_id}.npz',x=feat,y=y,active=active&(length>1e-20),frame=fs)
        count+=len(fs)
        if count%500==0:print('spatial training features',count,flush=True)
    write_json(folder/'summary.json',dict(frames=count,stride=stride,seconds=perf_counter()-started))


def fit(stride,steps,seeds):
    folder=OUT/f'train-s{stride}'
    if not (folder/'summary.json').is_file():raise ValueError('Missing completed training data')
    parts=[]
    for file in sorted(folder.glob('*.npz')):
        with np.load(file) as z:parts.append([z[k] for k in ('x','y','active')])
    features,y,active=[torch.from_numpy(np.concatenate(a)) for a in zip(*parts)]
    del parts
    torch.set_num_threads(2)
    for seed in seeds:
        started=perf_counter();torch.manual_seed(seed)
        net=ModeNet(features.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.003)
        rng=np.random.default_rng(seed+48087);n=8
        sequence=np.concatenate([rng.permutation(len(y)) for _ in range(1+steps*n//len(y))])
        curve=[]
        for s in range(steps):
            idx=sequence[s*n:(s+1)*n]
            prediction=net(features[idx])
            loss=F.smooth_l1_loss(prediction[active[idx]],y[idx].float()[active[idx]],beta=.3)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if (s+1)%128==0:curve.append([s+1,float(loss.detach())])
        out=OUT/f's{stride}-t{steps}'/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
        torch.save(dict(width=features.shape[-1],state=net.state_dict()),out/'net.pt')
        write_json(out/'train.json',dict(steps=steps,seed=seed,frames=len(y),unique_frames=len(np.unique(sequence[:steps*n])),
                   seconds=perf_counter()-started,curve=curve,parameters=sum(p.numel() for p in net.parameters())))
        print('mode network fit',seed,flush=True)


def prediction(x,net):
    feat,base,basis,scale,active=components(x)
    with torch.inference_mode():
        y=net(torch.from_numpy(feat)).numpy()
    delta=(y[...,0]+1j*y[...,1])*scale*active
    estimated=base+(delta[...,None,:]@basis.conj().swapaxes(-1,-2))[...,0,:]
    size=np.linalg.norm(estimated,axis=-1,keepdims=True)
    return estimated*np.linalg.norm(base,axis=-1,keepdims=True)/np.maximum(size,1e-28)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','fit']);p.add_argument('--stride',type=int,default=4)
    p.add_argument('--steps',type=int,default=1024);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    a=p.parse_args()
    if a.action=='prepare':prepare(a.stride)
    else:fit(a.stride,a.steps,a.seeds)
