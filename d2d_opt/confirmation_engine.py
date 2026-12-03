"""Causal inference functions for development replay and a future immutable confirmation."""
import importlib.util
import inspect
import json
import sys
import types
from pathlib import Path
import numpy as np
import torch
from scipy.stats import qmc
from d2d_beamforming.simulation import ROOT,TX_POWER,file_digest
from d2d_history.baseline_solver import solve
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional
from .predict_risk import posterior,conditioning
from .predict_doppler import predict

RESULT=ROOT/'results/optimization-v2'
def read(p):return json.loads(p.read_bytes())

def protected(mu,cov,weights,steps,empirical=None,warm=None):
    o=ConditionalObjective(mu,cov,weights,64,samples=empirical)
    initial=top_candidates(o,protected_candidates(mu,cov,weights),4)
    starts=[conventional(mu),initial] if warm is None else [initial,conventional(mu),warm[:,None]/np.sqrt(TX_POWER)]
    _,beam,_=next(o.trajectories(np.concatenate(starts,axis=1),[steps]))
    return beam

class Control:
    """Read train-fitted parameters once. Calls have no send-frame CSI or map identifiers."""
    def __init__(self,spec):
        self.spec=spec
        if spec['solver'] not in ('protected','ordinary','empirical'):
            raise ValueError('Unknown causal control solver')
        self.folder=ROOT/spec['posterior_folder']
        with np.load(self.folder/'calibration.npz') as d: self.cal={t:d[t] for t in d}
        self.params=tuple(read(self.folder/'summary.json')['params'])
        if spec['solver']=='empirical':
            with np.load(ROOT/spec['residual_table']) as d:self.table=d['residual']
            u=qmc.Sobol(64,scramble=True,seed=71032).random_base2(6).reshape(64,8,8)
            self.uid=(u*self.table.shape[1]).astype(int)
    def __call__(self,x,w,noise):
        if x.shape[1:]!=(self.spec['k'],8,8,4) or not np.iscomplexobj(x):
            raise ValueError('Expected full synchronous complex rows in chronological order')
        gain=np.sqrt(TX_POWER/noise)
        d=self.cal
        if self.params==('transfer',):
            from .predict_transfer import design,correction
            base,g,ramp,scale,X=design(x)
            mu=base+d['beta']*correction(X,g,d['coef'],ramp,scale)
            cov=d['covariance'][g]*ramp[..., :,None].conj()*ramp[...,None,:]*(scale[...,None,None]**2)
        else: mu,cov=posterior(x,self.params,d['covariance'])
        c=cov*(gain**2)*d['inflation']
        if self.spec['solver']=='protected': return protected(mu*gain,c,w,self.spec['steps'])
        warm=solve(mu*gain,c,w,count=64,steps=320,random_starts=4,tolerance=1e-6,fixed_steps=True)[0]
        if self.spec['solver']=='ordinary': return warm
        g,ramp,scale=conditioning(x,('fb',4,1e-5) if self.params==('transfer',) else self.params)
        z=mu*ramp.conj()
        anchor=np.take_along_axis(z,np.abs(z).argmax(-1)[...,None],axis=-1)
        transform=ramp*np.exp(1j*np.angle(anchor))*np.sqrt(scale)[...,None]
        err=self.table[g[:,None],self.uid[None]]*transform[:,None]*gain*self.spec['amplitude']
        h=mu[:,None]*gain+err
        center=h.mean(1); delta=h-center[:,None]
        ec=np.einsum('bsrti,bsrtj->brtij',delta.conj(),delta,optimize=True)/64
        return protected(center,ec,w,self.spec['steps'],h,warm)

class Method:
    def __init__(self,spec,seed):
        src=ROOT/spec['model_folder']/f'seed-{seed}'
        self.spec=spec;pkg=f'locked_beamformer_{seed}'
        for key in list(sys.modules):
            if key==pkg or key.startswith(pkg+'.'): del sys.modules[key]
        module=types.ModuleType(pkg);module.__path__=[str(src)];sys.modules[pkg]=module
        im=importlib.util.spec_from_file_location(pkg+'.learned',src/'learned.py')
        mod=importlib.util.module_from_spec(im);im.loader.exec_module(mod)
        cfg=read(src/'config.json')
        for name,digest in cfg['source_sha256'].items():
            if file_digest(src/name)!=digest: raise ValueError('Source differs from seed snapshot: '+name)
        kwargs={k:v for k,v in cfg['arguments'].items() if k in inspect.signature(mod.LearnedBeamformer).parameters}
        if cfg['history']!=spec['k'] or kwargs.get('context','lfm')!='lfm': raise ValueError('Not the requested LFM configuration')
        model=mod.LearnedBeamformer(**kwargs).cuda().eval()
        ck=torch.load(src/'checkpoint.pt',map_location='cpu',weights_only=True)
        if ck['revision']!=model.backbone.revision: raise ValueError('Pretrained backbone revision changed')
        model.tokenizer.load_state_dict(ck['tokenizer']);model.head.load_state_dict(ck['head'])
        if ck.get('adapters'): model.backbone.load_adapter_state_dict(ck['adapters'])
        self.model,self.mod=model,mod
        if spec['head']=='ranked':
            from .rate_rank import Ranker
            self.ranker=Ranker(58).eval()
            self.ranker.load_state_dict(torch.load(ROOT/spec['rank_folder']/f'seed-{seed}/ranker.pt',weights_only=True,map_location='cpu'))
    @torch.inference_mode()
    def read_hidden(self,x,weights,noise):
        cfg=self.spec; k=cfg['k'];model=self.model;mod=self.mod
        if x.shape[1:]!=(k,8,8,4): raise ValueError('Invalid observation')
        h=torch.as_tensor(x.astype(np.complex64),device='cuda')
        w=torch.as_tensor(weights.astype(np.float32),device='cuda')
        n=torch.full((len(h),),noise,dtype=torch.float32,device='cuda')
        z=model.encode(h,w,n)
        if cfg['head']=='native': return model.head(z,cfg['steps'])[0].cpu().numpy()
        mu,cov,wt=model.head.posterior(z)
        mu=mu.cpu().numpy().astype(complex);cov=cov.cpu().numpy().astype(complex);wt=wt.cpu().numpy().astype(float)
        if cfg['head']=='protected': return protected(mu,cov,wt,cfg['steps'])
        if 'features' in inspect.signature(mod.decode).parameters: f=mod.decode(z,model.head.final_norm,model.head.features)
        else:f=mod.decode(z,model.head.final_norm)
        ri=f[...,:k*8].reshape(len(x),8,8,k,4,2).contiguous()
        gain_index=getattr(model.head,'core_features',f.shape[-1])-4
        gain=torch.expm1(8*f[...,gain_index:gain_index+1]).clamp_min(0)
        history=(torch.view_as_complex(ri)*gain[...,None,:]).permute(0,3,1,2,4).cpu().numpy()
        return history,mu,cov,wt

    @torch.inference_mode()
    def rank(self,decoded):
        cfg=self.spec
        history,mu,cov,wt=decoded
        from .rate_rank import candidates
        v,features,e=candidates(history,wt,TX_POWER,None,None,False,decoded=(mu,cov),steps=cfg['steps'],
                               n_draws=cfg['draws'],alternatives=cfg['multiple'])
        rate=self.ranker(torch.from_numpy(features),torch.from_numpy(e)).numpy()
        return v[np.arange(len(v)),(rate*wt[:,None]).sum(-1).argmax(-1)]

    def __call__(self,x,weights,noise):
        output=self.read_hidden(x,weights,noise)
        return self.rank(output) if self.spec['head']=='ranked' else output
