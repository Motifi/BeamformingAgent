"""Generate joint beams for alternative four-port directions and receiver weights, from LFM hidden readouts."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from scipy.linalg import hadamard
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker,projections,rate
from .v3_direction_api import JointDirections
from .v3_direction_eval import candidate_sets,objective,propose
from .v3_spatial_modes import phase_align,predict_modes
from .v3_spatial_eval import BASE,MODEL,candidate_inputs,score_set


OUT=BASE.parent/'optimization-v3/mixed-solver'
POWER_ROOT=np.sqrt(TX_POWER)


def solve_candidates(history, point, error, head, cov, weights, anchors, ranker):
    spatial=phase_align(predict_modes(history),point)
    head=phase_align(head,point)
    blend=.5*(point+spatial)
    head_blend=.5*(point+head)
    original,_=candidate_sets(point,error,weights,anchors)
    pool=[original]
    proposals_even=error[:,::2]
    for center,scale in ((blend,1.),(spatial,1.),(head_blend,1.),(blend,.25),(blend,2.)):
        pool.append(propose(center[:,None]+scale*proposals_even,weights,24,6))
    # Each nonconstant Walsh contrast gives four receivers higher importance.
    # Reversing the contrast includes both groups. Rank orders use visible direct channel power.
    quality=(abs(point[:,np.arange(8),np.arange(8)])**2).sum(-1)*weights
    rank=np.argsort(np.argsort(-quality,axis=-1,kind='stable'),axis=-1)
    signs=hadamard(8)[1:]
    for mask in np.concatenate([signs,-signs],axis=0):
        varied_weights=weights*np.exp(.65*mask[rank])
        pool.append(propose(blend[:,None]+proposals_even[:,::4],varied_weights,12,3))
    candidates=np.concatenate(pool,axis=1)
    normalized=candidates/POWER_ROOT
    prior=objective(point[:,None]+error[:,1::2],weights)[0]
    blended=objective(blend[:,None]+error[:,1::2],weights)[0]
    pure=objective(spatial[:,None]+error[:,1::2],weights)[0]
    first=prior.evaluate(normalized,False)
    second=blended.evaluate(normalized,False)
    promising=np.argsort(-.5*(first+second),axis=1,kind='stable')[:,:10]
    starts=normalized[np.arange(len(history))[:,None],promising]
    refined=next(blended.trajectories(starts,[64],all_starts=True))[1]
    candidates=np.concatenate([candidates,refined],axis=1)
    normalized=candidates/POWER_ROOT
    joint=prior.evaluate(normalized,False)
    mixed=blended.evaluate(normalized,False)
    spectral=pure.evaluate(normalized,False)
    context=candidate_inputs(history,candidates)
    gaussian=score_set(context,point,cov,weights,ranker)
    spectral_rank=score_set(context,spatial,cov,weights,ranker)
    scoring=dict(empirical=joint,blended=mixed,ensemble=(joint+2*mixed+spectral)/4,
                 calibrated=.5*joint+.5*gaussian,
                 mixed_rank=.25*(joint+mixed+gaussian+spectral_rank))
    return candidates,scoring,original.shape[1]


def run(seed):
    start=perf_counter()
    joint=JointDirections(seed)
    frozen=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}'
    with np.load(frozen/'hidden-decoded.npz',allow_pickle=False) as data:
        history,mean,cov,weights,keys=[data[k] for k in ('history_norm','mean_norm','cov_norm','weights','ids')]
    anchors=[]
    for p in (frozen/'n32-s8-multiple-matched/ranked.npz',OUT.parent/f'spatial-modes/seed-{seed}/only_new.npz'):
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(keys,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1))
            anchors.append(z['beam'])
    anchors=np.stack(anchors,axis=1)
    ranker=Ranker(58).eval()
    ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',
                                    map_location='cpu',weights_only=True))
    out=OUT/f'seed-{seed}'
    out.mkdir(parents=True,exist_ok=True)
    beams,scores,values=[],{},[]
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,6):
            first=sum(len(chunk) for chunk in values)
            ix=slice(first,first+len(fs))
            np.testing.assert_array_equal(keys[ix],[(r.map_id,r.route_id,f) for f in fs])
            h=history[ix]
            wt=weights[ix].astype(float)
            point,err=joint.posterior(h,noise_w=r.noise_w,normalized=True)
            gain=np.sqrt(TX_POWER/r.noise_w)
            pool,rank,n=solve_candidates(h,point*gain,err*gain,mean[ix].astype(complex),cov[ix].astype(complex),wt,anchors[ix],ranker)
            np.testing.assert_allclose((abs(pool)**2).sum(-1),TX_POWER,rtol=3e-5,atol=1e-10)
            for tag,s in rank.items():scores.setdefault(tag,[]).append(s)
            beams.append(pool)
            # All proposals and the five usable scoring rules fixed before observing the target.
            values.append((rate(projections(r.h[fs].astype(complex),pool)/r.noise_w)*r.weights).sum(-1))
        print(seed,r.map_id,r.route_id,'complete',flush=True)
    full=np.concatenate(beams)
    actual=np.concatenate(values)
    assert len(actual)==624
    score={tag:np.concatenate(entries) for tag,entries in scores.items()}
    record={}
    for tag,s in score.items():
        choice=s.argmax(1)
        wsr=actual[np.arange(len(choice)),choice]
        record[tag]=aggregate(*keys[:,:2].T,wsr)
        save_npz(out/f'{tag}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=full[np.arange(len(choice)),choice],choice=choice,wsr=wsr)
    for tag,part in [('first-block',actual[:,:n]),('expanded',actual)]:
        record[tag+'_upper']=aggregate(*keys[:,:2].T,part.max(-1))
    save_npz(out/'candidates.npz',ids=keys,beam=full,truth_wsr=actual,**score)
    write_json(out/'summary.json',dict(seed=seed,frames=len(keys),candidate_count=full.shape[1],rows=record,
           seconds=perf_counter()-start,interface='All CSI and receiver weights for proposed beams originate in the last frozen LFM hidden state. Anchors are the two archived outputs of exactly this hidden-state interface.'))
    print(seed,{k:v['mean_wsr_bit_s_hz'] for k,v in record.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    for seed in parser.parse_args().seeds:run(seed)
