"""Continuous sphere-constrained updates using calibrated conditional interference powers."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker,rate,projections
from .v3_coordinate_field import evaluate_bank
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_joint_calibration import CalibratedRate,packed_inputs,OUT as CAL
from .v3_spatial_modes import phase_align,predict_modes
from .v3_spatial_eval import BASE,MODEL,candidate_inputs,score_set


OUT=BASE.parent/'optimization-v3/continuous'
SQRT=np.sqrt(TX_POWER)
IDS=np.arange(8)


def field(model,x,mean,err,weights,w):
    features,samples=packed_inputs(x,mean,err,weights,w*SQRT)
    t=torch.from_numpy(features);s=torch.from_numpy(samples)
    with torch.inference_mode():
        flags=model.direct.expand_as(s[:,:,0]).float()
        code=model.encoding(torch.cat([t.float()/4, flags[...,None]],axis=-1))
        shift,stretch=model.calibration(code).unbind(-1)
        shift=2*torch.tanh(shift);stretch=torch.exp(.7*torch.tanh(stretch))
    return shift.numpy()[:,:,None],stretch.numpy()[:,:,None]


def utility(samples,weights,w,shift,stretch):
    vol=np.einsum('bsrtp,bktp->bksrt',samples,w,optimize=True)
    power=abs(vol)**2
    logp=np.log1p(power)
    center=logp.mean(2,keepdims=True)
    raw=center+stretch*(logp-center)+shift
    adjusted=np.clip(raw,0,25)
    corrected=np.expm1(adjusted)
    score=(rate(corrected)*weights[:,None,None]).sum(-1).mean(2)
    return score,(vol,power,raw,adjusted,corrected)


def update(samples,weights,w,shift,stretch):
    value,(vol,power,raw,adj,corr)=utility(samples,weights,w,shift,stretch)
    total=1+corr.sum(-1)
    cross=corr.copy();cross[...,IDS,IDS]=0
    den=1+cross.sum(-1)
    # WSR derivative with respect to each received power. Includes the common log-power center.
    jac=np.broadcast_to(1/total[...,None],corr.shape).copy()
    jac-=(1-np.eye(8))/den[...,None]
    slope=jac*weights[:,None,None,:,None]*np.exp(adj)*((raw>0)&(raw<25))/np.log(2.)
    ds=(stretch*slope+(1-stretch)*slope.mean(2,keepdims=True))/(1+power)
    grad=np.einsum('bksrt,bsrtp->bktp',ds*vol,samples.conj(),optimize=True)/samples.shape[1]
    matrix=np.einsum('bksrt,bsrtp,bsrtq->bktpq',np.abs(ds),samples.conj(),samples,optimize=True)/samples.shape[1]
    diagonal=matrix.diagonal(axis1=-2,axis2=-1).real.mean(-1)
    matrix+=np.eye(4)*(1e-4*diagonal+.01)[...,None,None]
    inverse=np.linalg.solve(matrix,np.stack([grad,w],axis=-1))
    u,v=inverse[...,0],inverse[...,1]
    ratio=(w.conj()*u).sum(-1)/np.maximum((w.conj()*v).sum(-1).real,1e-30)
    direction=u-v*ratio[...,None]
    norm=np.linalg.norm(direction,axis=-1,keepdims=True)
    direction*=np.minimum(1.,.10/np.maximum(norm,1e-24))
    best=w.copy();best_value=value.copy()
    for step in (.125,.5,1.,2.):
        trial=w+step*direction
        trial/=np.linalg.norm(trial,axis=-1,keepdims=True)
        actual=utility(samples,weights,trial,shift,stretch)[0]
        mask=actual>best_value
        best=np.where(mask[...,None,None],trial,best);best_value=np.maximum(actual,best_value)
    return best


def run(seed):
    started=perf_counter();torch.set_num_threads(2)
    with np.load(OUT.parent/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        ids=z['ids'];pool=z['beam'];prior=z['mixed_rank']
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        hist,cov,wt=[z[k] for k in ('history_norm','cov_norm','weights')]
    joint=JointDirections(seed)
    state=torch.load(CAL/f's8-t512/seed-{seed}/model.pt',weights_only=True,map_location='cpu')
    model=CalibratedRate(state['channels']).eval();model.load_state_dict(state['parameters'])
    ranker=Ranker(58).eval();ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',weights_only=True,map_location='cpu'))
    out=OUT/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    output,truth_rows={},{};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,8):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            x=hist[sl];weights=wt[sl].astype(float)
            point,err=joint.posterior(x,noise_w=r.noise_w,normalized=True)
            gain=np.sqrt(TX_POWER/r.noise_w);point*=gain;err*=gain
            spatial=phase_align(predict_modes(x),point);mid=.5*(spatial+point)
            positions=np.argsort(-prior[sl],axis=-1,kind='stable')[:,[0,1,3,7,15]]
            initial=pool[sl][np.arange(len(fs))[:,None],positions]/SQRT
            branches=[initial]
            for fraction in (0.,.5,1.):
                w=initial.copy()
                for k in range(6):
                    if k in (0,2,4):
                        shift,stretch=field(model,x,mid,err,weights,w)
                        shift*=fraction;stretch=1+fraction*(stretch-1)
                    w=update(mid[:,None]+err[:,1::4],weights,w,shift,stretch)
                    if k in (0,2,5):branches.append(w)
            extra=np.concatenate(branches,axis=1)*SQRT
            # Rank the new continuous decisions under both past-trained utility estimators.
            context=candidate_inputs(x,extra)
            robust=objective(point[:,None]+err[:,1::2],weights)[0].evaluate(extra/SQRT,False)
            middle=objective(mid[:,None]+err[:,1::2],weights)[0].evaluate(extra/SQRT,False)
            rank=.25*(robust+middle+score_set(context,point,cov[sl],weights,ranker)+score_set(context,spatial,cov[sl],weights,ranker))
            calibration=evaluate_bank(model,x,mid,err,weights,extra)
            choices={'prior':np.zeros(len(fs),int),'ranked':rank.argmax(1),'calibration':calibration.argmax(1),
                     'mixed':(.5*rank+.5*calibration).argmax(1),'empirical':middle.argmax(1)}
            for tag,index in choices.items():
                decision=extra[np.arange(len(fs)),index]
                value=score_physical(r.h[fs],decision,r.weights,r.noise_w)[1]
                output.setdefault(tag,[]).append(decision);truth_rows.setdefault(tag,[]).append(value)
            true=(rate(projections(r.h[fs].astype(complex),extra)/r.noise_w)*r.weights).sum(-1)
            truth_rows.setdefault('new-upper',[]).append(true.max(-1))
            old_true=(rate(projections(r.h[fs].astype(complex),pool[sl])/r.noise_w)*r.weights).sum(-1)
            truth_rows.setdefault('union-upper',[]).append(np.maximum(true.max(-1),old_true.max(-1)))
        print('continuous',seed,r.map_id,r.route_id,flush=True)
    assert offset==len(ids)==624
    stats={k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in truth_rows.items()}
    for k,beams in output.items():
        save_npz(out/f'{k}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=np.concatenate(beams),wsr=np.concatenate(truth_rows[k]))
    write_json(out/'summary.json',dict(seed=seed,frames=624,rows=stats,seconds=perf_counter()-started,
               samples_per_update=16,starting_beams=5,score='Eight weighted receiver rates; frozen calibration, mean log-power derivative, trust-region search on each Tx power sphere.'))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],4) for k,v in stats.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    for seed in p.parse_args().seeds:run(seed)
