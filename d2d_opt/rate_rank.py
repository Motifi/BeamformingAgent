"""Learn a rate correction for ranking causally generated joint beams on fixed CSI."""
import argparse
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_history.baseline import batch,aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from d2d_beamforming.simulation import ROOT,TX_POWER,file_digest
from .predict_risk import conditioning,posterior
from .predict_doppler import predict
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional
from d2d_history.baseline_solver import draws

OUT=ROOT/'results/optimization-v2/rate-rank'
CAL=ROOT/'results/optimization-v2/prediction/k8-fb-4-1e-05-backtest-risk/calibration.npz'
PARAMS=('fb',4,1e-5)
IDS=np.arange(8)

def projections(h,w):
    return abs(np.einsum('brtp,bktp->bkrt',h,w,optimize=True))**2

def rate(p):
    sig=p[...,IDS,IDS]
    leak=p.copy()
    leak[...,IDS,IDS]=0
    den=1.+leak.sum(-1)
    return np.log1p(sig/den)/np.log(2)

def rx_features(p):
    leak=p.copy()
    leak[...,IDS,IDS]=0
    ordered=np.sort(leak,axis=-1)
    return np.stack([np.log1p(x) for x in (p[...,IDS,IDS],leak.sum(-1),ordered[...,-1],ordered[...,-2],ordered[...,-3])]+[rate(p)],axis=-1)

def proposals(mu,cov,weight,n_draws,steps):
    obj=ConditionalObjective(mu,cov,weight,n_draws)
    all_w=protected_candidates(mu,cov,weight)
    top=top_candidates(obj,all_w,8)
    varobj=ConditionalObjective(mu,cov*.0625,weight,n_draws)
    top2=top_candidates(varobj,all_w,4)
    starts=np.concatenate([top,top2,conventional(mu)],axis=1)
    _,v,conditional=next(obj.trajectories(starts,[steps],all_starts=True))
    return obj,v,conditional

def candidates(x,weight,noise,cal,inflation,train,decoded=None,steps=3,n_draws=16,alternatives=False):
    gain=np.sqrt(TX_POWER/noise)
    if decoded is None:
        mu,cov=posterior(x,PARAMS,cal)
        mu=mu*gain; cov=cov*(gain**2)*inflation
    else:
        mu,cov=decoded
    # Deliberately equal proposal and refinement rules for both ranking policies.
    obj,v,conditional=proposals(mu,cov,weight,n_draws,steps)
    if alternatives:
        from .predict_transfer import design,correction
        transfer=ROOT/'results/optimization-v2/prediction/k8-residual-transfer/calibration.npz'
        with np.load(transfer) as d:
            coef,beta,groups,mult=(d[tag] for tag in ('coef','beta','covariance','inflation'))
        base,g,ramp,scale,X=design(x[:,-8:])
        target=(base+beta*correction(X,g,coef,ramp,scale))*gain
        scatter=groups[g]*ramp[..., :,None].conj()*ramp[...,None,:]*(gain*scale[...,None,None])**2*mult
        # Vary the forecast and the degree of null protection, all from the same K observations.
        aligned=target*np.exp(1j*np.angle((target.conj()*mu).sum(-1)))[...,None]
        extra=[]
        variants=[(aligned,scatter),((aligned+mu)*.5,(cov+scatter)*.5),(mu,cov*.10),(mu,cov*4.)]
        if x.shape[1] in (16,24):
            cfg=('multiscale',2.0,1e-5)
            long_cal=ROOT/f'results/optimization-v2/prediction/k{x.shape[1]}-multiscale-2.0-1e-05-backtest-risk/calibration.npz'
            with np.load(long_cal) as z: cm,cv=posterior(x,cfg,z['covariance']);cv=cv*z['inflation']*gain**2
            variants.append((cm*gain,cv))
        for m,c in variants:
            _,vw,_=proposals(m,c,weight,n_draws,steps)
            extra.append(vw)
        v=np.concatenate([v,*extra],axis=1)
        conditional=obj.evaluate(v/np.sqrt(TX_POWER),False)
    w=v/np.sqrt(TX_POWER)
    last8=x[:,-8:]
    predlist=[mu,predict(last8,('fb',5,.0001))*gain,predict(x[:, -4:],('fb',3,1e-7))*gain]
    ps=[projections(h,w) for h in predlist]
    features=[rx_features(p) for p in ps]
    features.extend(rx_features(projections(x[:,j]*gain,w)) for j in (-1,-2,-4))
    cross=np.einsum('bkti,brtij,bktj->bkrt',w.conj(),cov,w,optimize=True).real.clip(0)
    features.extend([rx_features(cross),rx_features(ps[0]+cross)])
    hi=predict(last8[:,:-1],PARAMS)*gain
    features.append(rx_features(projections(hi,w))-rx_features(projections(x[:,-1]*gain,w)))
    # Independently calculate the conditional rate of each receiver on the same 16 draws.
    individual=[]
    for h in obj.h.transpose(1,0,2,3,4):
        individual.append(rate(projections(h,w)))
    rates=np.stack(individual)
    expected=rates.mean(0)
    features.append(np.stack([expected,rates.std(0),np.quantile(rates,.1,axis=0),np.quantile(rates,.9,axis=0)],axis=-1))
    np.testing.assert_allclose((expected*weight[:,None]).sum(-1),conditional,rtol=1e-8,atol=1e-8)
    return v,np.concatenate(features,axis=-1).astype('float32'),expected.astype('float32')

def prepare(split,stride,k=8):
    started=perf_counter()
    with np.load(CAL) as z: cal=z['covariance']; mult=z['inflation']
    parts=[]
    for r in load_routes(split):
        fs=r.frames[::stride]
        for frames in np.array_split(fs,max(1,int(np.ceil(len(fs)/8)))):
            x=batch(r,k,frames)
            weight=np.tile(r.weights,(len(x),1))
            decoded=None
            if k in (16,24):
                m,c=posterior(x,('multiscale',2.,1e-5),cal)
                decoded=(m*np.sqrt(TX_POWER/r.noise_w),c*(TX_POWER/r.noise_w)*mult)
            elif k==8 and CAL.parent.name=='k8-residual-transfer':
                from .predict_transfer import design,correction
                with np.load(CAL) as rr: co,beta=rr['coef'],rr['beta']
                base,g,ramp,scale,X=design(x)
                m=base+beta*correction(X,g,co,ramp,scale)
                c=cal[g]*ramp[..., :,None].conj()*ramp[...,None,:]*scale[...,None,None]**2
                decoded=(m*np.sqrt(TX_POWER/r.noise_w),c*(TX_POWER/r.noise_w)*mult)
            v,features,expected=candidates(x,weight,r.noise_w,cal,mult,split=='train',decoded=decoded)
            true=rate(projections(r.h[frames].astype(np.complex128)/np.sqrt(r.noise_w),v))
            ids=np.stack([np.full(len(x),r.map_id),np.full(len(x),r.route_id),frames],axis=-1)
            parts.append((features,expected,true.astype('float32'),weight.astype('float32'),ids,
                          v if split=='dev' else np.empty((len(x),0))))
    vals=[np.concatenate(a) for a in zip(*parts)]
    name=OUT/f'{split}-stride{stride}.npz'
    save_npz(name,**dict(zip(('features','expected','true','weight','ids','beam'),vals)))
    write_json(name.with_suffix('.json'),dict(calibration_sha256=file_digest(CAL),frames=len(vals[0]),stride=stride,
        k=k,seconds=perf_counter()-started,draws=16,updates=3,candidates=14,truth='only training supervision or postdecision scoring'))
    print(name,vals[0].shape,perf_counter()-started,flush=True)

class Ranker(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(size,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,f,expected): return expected+self.net(f).squeeze(-1)

def load(split,stride):
    with np.load(OUT/f'{split}-stride{stride}.npz') as d:
        return [torch.from_numpy(d[key]) for key in ('features','expected','true','weight')],d['ids'],d['beam']

def train(seeds,steps,stride):
    torch.set_num_threads(2)
    (feat,e,y,wt),_,_=load('train',stride)
    (fd,ed,yd,wd),ids,beams=load('dev',1)
    keys=ids[:,:2].T
    baseline=(ed*wd[:,None]).sum(-1).argmax(1)
    actual=(yd.double()*wd[:,None].double()).sum(-1)
    ar=torch.arange(len(yd)); ref=aggregate(*keys,actual[ar,baseline].numpy())
    for seed in seeds:
        started=perf_counter(); torch.manual_seed(seed)
        model=Ranker(feat.shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        perms=np.concatenate([np.random.default_rng(seed+100*j).permutation(len(y)) for j in range(1+steps*24//len(y))])[:steps*24]
        curve=[]
        for step in range(steps):
            i=perms[step*24:(step+1)*24]
            pred=model(feat[i],e[i])
            group=(pred*wt[i,None]).sum(-1)
            score=(y[i]*wt[i,None]).sum(-1)
            center=lambda v:v-v.mean(1,keepdim=True)
            loss=F.smooth_l1_loss(pred,y[i])+.5*F.smooth_l1_loss(center(group),center(score))
            opt.zero_grad();loss.backward();opt.step()
            if (step+1)%128==0: curve.append([step+1,float(loss.detach())])
        with torch.no_grad():
            pp=torch.cat([model(f,m) for f,m in zip(fd.split(32),ed.split(32))])
            sel=(pp*wd[:,None]).sum(-1).argmax(1)
        row=actual[ar,sel].numpy()
        stats=aggregate(*keys,row)
        folder=OUT/f's{steps}-stride{stride}'/f'seed-{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        torch.save(model.state_dict(),folder/'ranker.pt')
        save_npz(folder/'dev-beams.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],
                 beam=beams[np.arange(len(sel)),sel.numpy()],wsr=row)
        result=dict(wsr=stats,map_comparison=paired_maps([stats['map_wsr']],ref['map_wsr']),baseline=ref,
             matched_selection_fraction=float((sel==baseline).float().mean()),seconds=perf_counter()-started,
             unique_train_frames=int(len(np.unique(perms))),draw_count=len(perms),training_curve=curve,
             note='Train-only supervised numerical ranker, no language-model backbone. Same causal proposal list across the paired selection rules.')
        write_json(folder/'summary.json',result)
        print(seed,result['map_comparison'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','dev','fit'))
    p.add_argument('--stride',type=int,default=4); p.add_argument('--steps',type=int,default=512)
    p.add_argument('--k',type=int,choices=[8,16,24],default=8);p.add_argument('--latest',action='store_true')
    a=p.parse_args()
    if a.latest or a.k!=8:
        OUT=OUT.parent/f'rate-rank-latest{a.k}'
        predname='k8-residual-transfer' if a.k==8 else f'k{a.k}-multiscale-2.0-1e-05-backtest-risk'
        CAL=CAL.parent.parent/predname/'calibration.npz'
    OUT.mkdir(exist_ok=True,parents=True)
    if a.action=='fit': train([0,1,2],a.steps,a.stride)
    else: prepare(a.action,a.stride,a.k)
