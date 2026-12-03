"""Replay the 196-beam candidate generator from the raw allowed history."""
import argparse
import hashlib
import json
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes,history
from .confirmation_engine import Method
from .v3_direction_api import JointDirections
from .v3_spatial_eval import BASE,make_decisions
from .v3_mixed_solver import solve_candidates,OUT


class MixedPolicy:
    def __init__(self,seed):
        doc=json.loads((BASE/'confirmation/lock.json').read_bytes())
        self.hidden=Method(doc['spec']['method'],seed)
        self.forecast=JointDirections(seed)
        self.seed=seed

    def __call__(self,observation,weights,noise):
        decoded=self.hidden.read_hidden(observation,weights,noise)
        return self.solve(decoded,self.anchors(decoded),noise)

    def anchors(self,decoded):
        x,mu,cov,wt=decoded
        pool,choices,_=make_decisions(x,mu,cov,wt,self.hidden.ranker)
        pos=np.arange(len(x))
        return np.stack([pool[pos,choices['original']],pool[pos,choices['only_new']]],axis=1)

    def solve(self,decoded,anchors,noise):
        x,mu,cov,wt=decoded
        point,err=self.forecast.posterior(x,noise_w=noise,normalized=True)
        gain=np.sqrt(TX_POWER/noise)
        decisions,scores,_=solve_candidates(x,point*gain,err*gain,mu,cov,wt,anchors,self.hidden.ranker)
        return decisions[np.arange(len(x)),scores['mixed_rank'].argmax(1)]


def replay(seed,full):
    started=perf_counter();torch.set_num_threads(2)
    dev=load_routes('dev')
    model=MixedPolicy(seed)
    out=OUT/f'seed-{seed}'
    reference=out/'mixed_rank.npz'
    with np.load(reference,allow_pickle=False) as z:
        keys=np.stack([z[k] for k in ('map_id','route','frame')],axis=-1)
        expected,old_scores=z['beam'],z['wsr']
    # Match original device batch boundaries exactly, including the model encoder's finite precision.
    offset=0;all_beams=[];score=[];ids=[];powers=[];projectors=[]
    for r in dev:
        if not full and offset:break
        selected=r.frames if full else np.array_split(r.frames,5)[0]
        parts=[];anchors=[]
        for frames in (np.array_split(selected,5) if full else [selected]):
            weights=np.tile(r.weights,(len(frames),1))
            decoded=model.hidden.read_hidden(batch(r,24,frames),weights,r.noise_w)
            parts.append(decoded);anchors.append(model.anchors(decoded))
        full_decoded=[np.concatenate(items) for items in zip(*parts)]
        full_anchors=np.concatenate(anchors)
        for local in (np.array_split(np.arange(len(selected)),6) if full else [np.arange(len(selected))]):
            frames=selected[local]
            ix=slice(offset,offset+len(frames));offset=ix.stop
            np.testing.assert_array_equal(keys[ix],[(r.map_id,r.route_id,f) for f in frames])
            w=model.solve([a[local] for a in full_decoded],full_anchors[local],r.noise_w)
            actual=score_physical(r.h[frames],w,r.weights,r.noise_w)[1]
            proj=lambda a:a[..., :,None]*a[...,None,:].conj()
            pdiff=np.max(abs(proj(w)-proj(expected[ix])))
            np.testing.assert_allclose(proj(w),proj(expected[ix]),atol=5e-11,rtol=4e-5)
            np.testing.assert_allclose(actual,old_scores[ix],atol=5e-6,rtol=1e-7)
            score.extend(actual);ids.extend(keys[ix]);all_beams.append(w);projectors.append(float(pdiff))
            powers.append(float(np.max(abs((abs(w)**2).sum(-1)-TX_POWER))))
    first=dev[0];f=int(first.frames[0]);weight=first.weights[None]
    clean=history(first.h,f,24)
    changed=first.h.copy();changed[f:]=100+200j
    a=model(clean[None],weight,first.noise_w)
    b=model(history(changed,f,24)[None],weight,first.noise_w)
    truncated=model(history(first.h[:f],f,24)[None],weight,first.noise_w)
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,truncated)
    ids=np.asarray(ids)
    raw=np.concatenate(all_beams)
    tag='complete' if full else 'smoke'
    save_npz(out/f'replay-{tag}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=raw,wsr=score)
    report=dict(seed=seed,frames=len(raw),expected=file_digest(reference),score=aggregate(*ids[:,:2].T,np.asarray(score)),
                max_projector_error=max(projectors),max_power_error_w=max(powers),poisoned_future_equal=True,
                removed_future_equal=True,physical_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),seconds=perf_counter()-started)
    write_json(out/f'replay-{tag}.json',report);print(seed,tag,len(raw),max(projectors),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--full',action='store_true')
    args=p.parse_args()
    for seed in args.seeds:replay(seed,args.full)
