"""On 624 development frames compare nonlinear/linear posteriors with identical beams and rules."""
import json
import argparse
from time import perf_counter

from .predict_nonlinear import LINEAR,load_predictor,seed_folder
from .predict_study import LARGE,PROTOCOL_ID,aggregate,batch,errors,load_routes,paired_maps,parallel_solve,reference_beams,save_npz,write_json
from .portfolio import ConditionalObjective
from .rate_rank import proposals
from d2d_beamforming.metrics import TX_POWER,score_physical
import numpy as np
import torch


def run(seed):
    start=perf_counter();torch.set_num_threads(2)
    folder=seed_folder(seed);net=load_predictor(seed=seed);dev=load_routes('dev');ref=reference_beams()
    with np.load(LINEAR/'dev-posterior.npz') as a:
        data={k:a[k] for k in a.files if k!='protocol_id'}
    data['truth']=np.concatenate([r.h[r.frames] for r in dev]);old_mu=data['mean'].copy()
    new_mu=[];projected=[];offset=0;scale_replay=0.
    for r in dev:
        x=batch(r,8,r.frames);h=net(x);new_mu.extend(h)
        count=len(x);sl=slice(offset,offset+count);offset+=count
        beams=np.stack([ref[r.map_id,r.route_id,f-1] for f in r.frames]);projected.append([
             errors(mean,r.h[r.frames],beams,r.noise_w) for mean in [old_mu[sl],h]])
        gain=np.sqrt(TX_POWER/r.noise_w)
        # A common input conversion between physical CSI and the LFM's decoded
        # noise-normalized CSI must produce the same four-port directions.
        alt=net(x[:1].astype(np.complex128)*gain)/gain
        scale_replay=max(scale_replay,float((np.abs(h[:1]-alt)/np.maximum(np.linalg.norm(h[:1],axis=-1,keepdims=True),1e-13)).max()))
    new_mu=np.stack(new_mu);data['mean']=new_mu
    result=parallel_solve(data,1.,LARGE)
    solved=aggregate(data['map_id'],data['route'],result['wsr'])
    base=json.loads((LINEAR/'summary.json').read_bytes())
    diff=paired_maps([solved['map_wsr']],base['map_wsr'])
    save_npz(folder/'dev-wmmse.npz',protocol_id=PROTOCOL_ID,**{k:data[k] for k in ('map_id','route','frame')},**result)
    save_npz(folder/'dev-mean.npz',protocol_id=PROTOCOL_ID,**{k:data[k] for k in ('map_id','route','frame')},mean=new_mu)
    wsr=[[],[]];chosen=[[],[]];picked=[[],[]];offset=0;offline=[]
    for r in dev:
        for fs in np.array_split(r.frames,5):
            end=offset+len(fs);sl=slice(offset,end);offset=end
            gain=np.sqrt(TX_POWER/r.noise_w);cov=data['covariance'][sl]*gain**2;wt=data['weights'][sl]
            scenarios=[(m[sl]*gain,cov) for m in (old_mu,new_mu)]
            objectives=[];sets=[]
            for mu,c in scenarios:
                obj,beam,_=proposals(mu,c,wt,32,12);objectives.append(obj);sets.append(beam)
            beams=np.concatenate(sets,axis=1)
            for j,obj in enumerate(objectives):
                ind=obj.evaluate(beams/np.sqrt(TX_POWER),False).argmax(1)
                outgoing=beams[np.arange(len(fs)),ind]
                s=score_physical(r.h[fs],outgoing,wt,r.noise_w)[1]
                chosen[j].extend(ind);wsr[j].extend(s);picked[j].extend(outgoing)
            pred=np.einsum('brtp,bjtp->bjrt',r.h[fs].astype(complex),beams)
            pg=abs(pred)**2;idx=np.arange(8);sig=pg[...,idx,idx].copy();pg[...,idx,idx]=0
            offline.extend((wt[:,None]*np.log2(1+sig/(r.noise_w+pg.sum(-1)))).sum(-1).max(1))
    scores=[aggregate(data['map_id'],data['route'],np.array(s)) for s in wsr]
    paired=paired_maps([scores[1]['map_wsr']],scores[0]['map_wsr'])
    save_npz(folder/'dev-common-candidates.npz',**{k:data[k] for k in ('map_id','route','frame')},
             linear_indices=chosen[0],nonlinear_indices=chosen[1],linear_beam=picked[0],nonlinear_beam=picked[1],
             linear_wsr=wsr[0],nonlinear_wsr=wsr[1],offline_best_wsr=offline)
    diag=[{k:float(np.mean([r[j][k] for r in projected])) for k in projected[0][0]} for j in (0,1)]
    write_json(folder/'evaluation.json',dict(protocol=PROTOCOL_ID,k=8,seed=seed,dev_frames=624,phase_probe=['linear','nonlinear'],
                projected_errors=diag,fixed_solver=dict(budget=LARGE,comparison=diff,nonlinear=solved),
                frozen_candidate_pool=dict(count=beams.shape[1],refinement_steps=12,draws=32,
                     generation='Common union of 14 linear-posterior and 14 nonlinear-posterior beams, with the old covariance and identical draws.',
                     comparison=paired,linear=scores[0],nonlinear=scores[1],changed=float(np.mean(np.array(chosen[0])!=chosen[1])),
                     offline_only=aggregate(data['map_id'],data['route'],np.asarray(offline))['mean_wsr_bit_s_hz']),
                largest_scale_equivariance_error=scale_replay,seconds=perf_counter()-start))
    print('Fixed solver',diff,'same 28 candidate beams',paired,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    run(p.parse_args().seed)
