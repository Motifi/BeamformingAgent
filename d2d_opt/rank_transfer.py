"""Evaluate a frozen rate ranker using only the numeric readout of a real LFM hidden state."""
import argparse
import importlib.util
import inspect
import sys
import types
from time import perf_counter
import json
import numpy as np
import torch
from d2d_beamforming.metrics import score_physical,TX_POWER
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import batch,save_npz,write_json,aggregate
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .rate_rank import Ranker,candidates,OUT as RANK

OUT=ROOT/'results/optimization-v2/rank-transfer'
MODEL=ROOT/'results/optimization-v2/learned/hidden-fb-risk-t512'

def export(seeds):
    rs=load_routes('dev')
    for seed in seeds:
        src=MODEL/f'seed-{seed}'
        package=f'archived_rank_context_{seed}'
        module=types.ModuleType(package);module.__path__=[str(src)]
        sys.modules[package]=module
        spec=importlib.util.spec_from_file_location(f'{package}.learned',src/'learned.py')
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        conf=json.loads((src/'config.json').read_bytes())
        k=conf['history']
        for fname,h in conf['source_sha256'].items():
            if (src/fname).exists(): assert file_digest(src/fname)==h
        with torch.inference_mode():
            accepted=inspect.signature(mod.LearnedBeamformer).parameters
            kwargs={key:val for key,val in conf['arguments'].items() if key in accepted}
            model=mod.LearnedBeamformer(**kwargs).cuda().eval()
            ck=torch.load(src/'checkpoint.pt',weights_only=True,map_location='cpu')
            assert model.backbone.revision==ck['revision']
            model.tokenizer.load_state_dict(ck['tokenizer']);model.head.load_state_dict(ck['head'])
            if ck.get('adapters'): model.backbone.load_adapter_state_dict(ck['adapters'])
            rows=[];rids=[];worst=0.
            for r in rs:
                for frames in np.array_split(r.frames,5):
                    h=torch.from_numpy(batch(r,k,frames).astype(np.complex64)).cuda()
                    wt=torch.tensor(np.tile(r.weights,(len(h),1)),dtype=torch.float32,device='cuda')
                    n=torch.full((len(h),),r.noise_w,dtype=torch.float32,device='cuda')
                    z=model.encode(h,wt,n)
                    if 'features' in inspect.signature(mod.decode).parameters:
                        size=getattr(model.head,'features',mod.feature_count(k))
                        f=mod.decode(z,model.head.final_norm,size)
                    else: f=mod.decode(z,model.head.final_norm)
                    mu,cov,weight=model.head.posterior(z)
                    ri=f[...,:k*8].reshape(len(h),8,8,k,4,2).contiguous()
                    if hasattr(model.head,'core_features'): gain_idx=model.head.core_features-4
                    else: gain_idx=f.shape[-1]-4
                    scale=torch.expm1(8*f[...,gain_idx:gain_idx+1]).clamp_min(0)
                    x=(torch.view_as_complex(ri)*scale[...,None,:]).permute(0,3,1,2,4)
                    # Audit uses the original observation only after all head inputs are produced.
                    normalized=h*torch.sqrt(TX_POWER/n)[:,None,None,None,None]
                    rel=(x-normalized).abs()/(1+normalized.abs())
                    worst=max(worst,rel.max().item())
                    rows.append([a.cpu().numpy() for a in (x,mu,cov,weight)])
                    rids.extend((r.map_id,r.route_id,int(i)) for i in frames)
        folder=OUT/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
        tensors={name:np.concatenate(vals) for name,vals in zip(('history_norm','mean_norm','cov_norm','weights'),zip(*rows))}
        save_npz(folder/'hidden-decoded.npz',ids=np.array(rids),**tensors)
        write_json(folder/'decode-audit.json',dict(seed=seed,k=k,model_folder=str(MODEL),checkpoint_sha256=file_digest(src/'checkpoint.pt'),
             max_abs_over_one_plus_input_magnitude=worst,source_sha256=file_digest(src/'learned.py'),
             hidden_only=True,inputs='Posterior, chronological CSI and weights decoded from final LFM hidden states.'))
        del ck,model
        torch.cuda.empty_cache()
        print(seed,worst,flush=True)

def score(seed,steps,draws,extra=False,matched=False):
    start=perf_counter();torch.set_num_threads(2)
    folder=OUT/f'seed-{seed}'
    with np.load(folder/'hidden-decoded.npz') as z:
        x=z['history_norm'];mu=z['mean_norm'].astype(complex);cov=z['cov_norm'].astype(complex)
        wt=z['weights'].astype(float);ids=z['ids']
    rank_root=RANK.parent/f'rate-rank-latest{x.shape[1]}' if matched else RANK
    rank_file=rank_root/f's512-stride4/seed-{seed}/ranker.pt'
    net=Ranker(58);net.load_state_dict(torch.load(rank_file,map_location='cpu',weights_only=True));net.eval()
    out=folder/(f'n{draws}-s{steps}'+('-multiple' if extra else '')+('-matched' if matched else ''));out.mkdir(exist_ok=True)
    rows=[];posthoc=[];offset=0
    with torch.inference_mode():
        for r in load_routes('dev'):
            for fs in np.array_split(r.frames,5):
                sl=slice(offset,offset+len(fs)); offset=sl.stop
                np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
                beam,f,e=candidates(x[sl],wt[sl],TX_POWER,None,None,False,
                                    decoded=(mu[sl],cov[sl]),steps=steps,n_draws=draws,alternatives=extra)
                pred=net(torch.from_numpy(f),torch.from_numpy(e)).numpy()
                choose=lambda rates:beam[np.arange(len(fs)),(rates*wt[sl,None]).sum(-1).argmax(-1)]
                wr,we=choose(pred),choose(e)
                s=score_physical(r.h[fs],wr,r.weights,r.noise_w)[1]
                se=score_physical(r.h[fs],we,r.weights,r.noise_w)[1]
                rows.append((wr,s,we,se))
                # Score the already fixed proposals after both decisions. This is only
                # an upper bound on selection within this list and is never fed to the ranker.
                truth=r.h[fs].astype(np.complex128)
                p=abs(np.einsum('brtp,bktp->bkrt',truth,beam))**2
                sig=p.diagonal(axis1=-2,axis2=-1).copy()
                p[...,np.arange(8),np.arange(8)]=0.
                hindsight=(np.log2(1+sig/(r.noise_w+p.sum(-1)))*r.weights).sum(-1)
                posthoc.append(hindsight.max(-1))
    wr,s,we,se=[np.concatenate(a) for a in zip(*rows)]
    header=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2])
    for name,w,wsr in [('ranked',wr,s),('conditional',we,se)]:
        save_npz(out/f'{name}.npz',**header,beam=w,wsr=wsr)
    a=aggregate(*ids[:,:2].T,s);b=aggregate(*ids[:,:2].T,se)
    rr=paired_maps([a['map_wsr']],b['map_wsr'])
    write_json(out/'summary.json',dict(seed=seed,k=x.shape[1],model_folder=MODEL.name,steps=steps,draws=draws,multiple=extra,
        rank_folder=str(rank_file.parent.parent.relative_to(ROOT)),ranker_sha256=file_digest(rank_file),
        ranked=a,conditional=b,paired=rr,post_scoring_candidate_upper_bound=aggregate(*ids[:,:2].T,np.concatenate(posthoc)),
        seconds=perf_counter()-start))
    print(seed,rr['model'],rr['baseline'],rr['ci95'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['export','score'])
    p.add_argument('--steps',type=int,default=12);p.add_argument('--draws',type=int,default=32)
    p.add_argument('--multiple',action='store_true')
    p.add_argument('--matched',action='store_true')
    p.add_argument('--model',default=MODEL.name)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=p.parse_args()
    if a.model!=MODEL.name:
        MODEL=MODEL.parent/a.model
        OUT=OUT.parent/('rank-transfer-'+MODEL.name)
    if a.action=='export': export(a.seeds)
    else:
        for seed in a.seeds: score(seed,a.steps,a.draws,a.multiple,a.matched)
