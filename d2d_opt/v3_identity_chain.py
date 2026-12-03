"""Run the full v3 policy on the matched identity encoder's independently trained task modules."""
import argparse
import importlib.util
import inspect
import json
import sys
import types
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker
from .confirmation_engine import Method
from .v3_direction_api import JointDirections
from .v3_mixed_solver import solve_candidates
from .v3_spatial_eval import BASE,make_decisions


MODEL='hidden-multiscale-implicit-identity-t1024-k24'
OUT=BASE.parent/'optimization-v3/identity-chain'


class IdentityDecoder:
    read_hidden=Method.read_hidden

    def __init__(self,seed):
        folder=BASE/'learned'/MODEL/f'seed-{seed}'
        cfg=json.loads((folder/'config.json').read_bytes())
        for filename,digest in cfg['source_sha256'].items():
            if file_digest(folder/filename)!=digest:raise ValueError(filename)
        if cfg['arguments']['context']!='identity' or cfg['history']!=24:raise ValueError('Incorrect ablation')
        package=f'v3_identity_seed_{seed}'
        mod=types.ModuleType(package);mod.__path__=[str(folder)];sys.modules[package]=mod
        spec=importlib.util.spec_from_file_location(package+'.learned',folder/'learned.py')
        self.mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.mod)
        params=inspect.signature(self.mod.LearnedBeamformer).parameters
        self.model=self.mod.LearnedBeamformer(**{k:v for k,v in cfg['arguments'].items() if k in params}).cuda().eval()
        ck=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
        if self.model.backbone.revision!=ck['revision'] or ck.get('adapters'):raise ValueError('Unexpected identity model')
        self.model.tokenizer.load_state_dict(ck['tokenizer']);self.model.head.load_state_dict(ck['head'])
        self.spec={'k':24,'head':'ranked'}
        self.ranker=Ranker(58).eval();self.ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',map_location='cpu',weights_only=True))


def build(seed):
    start=perf_counter();torch.set_num_threads(2)
    folder=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}'
    decoded=folder/'hidden-decoded.npz';ck=BASE/'learned'/MODEL/f'seed-{seed}/checkpoint.pt'
    metadata=json.loads((folder/'decode-audit.json').read_bytes())
    if file_digest(ck)!=metadata['checkpoint_sha256']:raise ValueError('Identity checkpoint changed')
    with np.load(decoded,allow_pickle=False) as z:
        hist,mean,cov,wt,keys=(z[k] for k in ('history_norm','mean_norm','cov_norm','weights','ids'))
    with np.load(folder/'n32-s8-multiple-matched/ranked.npz') as z:
        np.testing.assert_array_equal(keys,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1));anchor=z['beam']
    ranker=Ranker(58).eval();ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',map_location='cpu',weights_only=True))
    joint=JointDirections(seed);offset=0;beams=[];priors=[]
    for r in load_routes('dev'):
        span=np.arange(offset,offset+len(r.frames));offset+=len(r.frames)
        np.testing.assert_array_equal(keys[span],[(r.map_id,r.route_id,f) for f in r.frames])
        both=[]
        for ix in np.array_split(span,5):
            b,index,_=make_decisions(hist[ix],mean[ix].astype(complex),cov[ix].astype(complex),wt[ix].astype(float),ranker)
            pos=np.arange(len(ix));old=b[pos,index['original']]
            np.testing.assert_allclose(old,anchor[ix],rtol=1e-7,atol=1e-11)
            both.append(np.stack([old,b[pos,index['only_new']]],axis=1))
        anchors=np.concatenate(both)
        for sub in np.array_split(np.arange(len(r.frames)),6):
            ix=span[sub];gain=np.sqrt(TX_POWER/r.noise_w)
            point,err=joint.posterior(hist[ix],noise_w=r.noise_w,normalized=True)
            b,s,_=solve_candidates(hist[ix],point*gain,err*gain,mean[ix].astype(complex),cov[ix].astype(complex),
                                   wt[ix].astype(float),anchors[sub],ranker)
            beams.append(b);priors.append(s['mixed_rank'])
        print('identity candidate bank',seed,r.map_id,r.route_id,flush=True)
    assert offset==len(keys)==624
    folder=OUT/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/'candidates.npz',ids=keys,beam=np.concatenate(beams),mixed_rank=np.concatenate(priors))
    write_json(folder/'preparation.json',dict(seed=seed,frames=offset,checkpoint_sha256=file_digest(ck),decoder_sha256=file_digest(decoded),
               elapsed=perf_counter()-start,original_anchor_matches=True,candidates=196))


def evaluate(seed):
    from .v3_scenario_runtime import ScenarioPolicy
    start=perf_counter();torch.set_num_threads(2)
    folder=OUT/f'seed-{seed}';src=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}'/'hidden-decoded.npz'
    with np.load(folder/'candidates.npz',allow_pickle=False) as z:keys,bank,prior=(z[k] for k in ('ids','beam','mixed_rank'))
    with np.load(src,allow_pickle=False) as z:
        np.testing.assert_array_equal(keys,z['ids']);h,mu,cov,wt=(z[k] for k in ('history_norm','mean_norm','cov_norm','weights'))
    policy=ScenarioPolicy(seed,decoder=IdentityDecoder(seed));offset=0;allbeams={};values={}
    for route in load_routes('dev'):
        span=np.arange(offset,offset+len(route.frames));offset+=len(span)
        np.testing.assert_array_equal(keys[span],[(route.map_id,route.route_id,f) for f in route.frames])
        # Re-encode raw histories with the bypassed context and compare every archived decoder value.
        for sub in np.array_split(np.arange(len(span)),5):
            ix=span[sub];w=np.broadcast_to(route.weights,(len(ix),8)).copy()
            decoded=policy.hidden.read_hidden(batch(route,24,route.frames[sub]),w,route.noise_w)
            for current,saved in zip(decoded,(h[ix],mu[ix],cov[ix],wt[ix]),strict=True):np.testing.assert_array_equal(current,saved)
        cache=folder/f'route-{route.map_id}-{route.route_id}.npz'
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                np.testing.assert_array_equal(keys[span],z['ids']);output={k:z[k] for k in ('coordinate','continuous','mixed')}
        else:
            output={};weights=wt[span].astype(float);gain=np.sqrt(TX_POWER/route.noise_w)
            def posterior_at(ix):
                p,e=policy.joint.posterior(h[ix],normalized=True,noise_w=route.noise_w)
                return p*gain,e*gain
            for name,splits,method in [('coordinate',13,policy.coordinates),('continuous',8,policy.continuous)]:
                rows=[]
                for sub in np.array_split(np.arange(len(span)),splits):
                    ix=span[sub];point,error=posterior_at(ix)
                    result=method(h[ix],cov[ix].astype(complex),weights[sub],point,error,bank[ix],prior[ix])
                    rows.append(result[0] if name=='coordinate' else result)
                output[name]=np.concatenate(rows)
            anchors=np.stack([output['coordinate'],output['continuous']],axis=1);rows=[]
            for sub in np.array_split(np.arange(len(span)),10):
                ix=span[sub];point,error=posterior_at(ix)
                rows.append(policy.scenario_beam(h[ix],weights[sub],point,error,bank[ix],anchors[sub],route.noise_w))
            output['mixed']=np.concatenate(rows)
            save_npz(cache,ids=keys[span],**output)
        for name,w in output.items():
            allbeams.setdefault(name,[]).append(w);values.setdefault(name,[]).append(score_physical(route.h[route.frames],w,route.weights,route.noise_w)[1])
        print('identity physical WSR',seed,route.map_id,route.route_id,flush=True)
    assert offset==len(keys)==624
    rows={k:aggregate(*keys[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    for name,v in allbeams.items():save_npz(folder/f'{name}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=np.concatenate(v),wsr=np.concatenate(values[name]))
    write_json(folder/'summary.json',dict(seed=seed,frames=offset,rows=rows,raw_identity_decoder_exact=True,seconds=perf_counter()-start))
    print(seed,{k:v['mean_wsr_bit_s_hz'] for k,v in rows.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--stage',choices=('build','evaluate'),default='build');args=p.parse_args()
    for seed in args.seeds:(build if args.stage=='build' else evaluate)(seed)
