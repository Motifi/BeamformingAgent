"""Evaluate the same causal scoring rule on the full scenario bank and its shortlist."""
import argparse
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical, TX_POWER
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker, projections, rate
from .v3_coordinate_field import evaluate_bank
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_doppler_api import DopplerPoint
from .v3_joint_calibration import CalibratedRate, OUT as CAL
from .v3_local_risk_api import recolor_innovations
from .v3_scenarios import scenarios, SQRT, OUT as SCENARIOS
from .v3_spatial_eval import BASE, MODEL, candidate_inputs, score_set
from .v3_spatial_modes import phase_align, predict_modes


OUT=SCENARIOS.parent/'full-ranking'


def load_beam(path, keys):
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(keys,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1))
        return z['beam']


def generate(history, weights, center, error, doppler, spatial, old, anchors):
    mid=.5*doppler+.25*(center+spatial)
    local=recolor_innovations(history,mid,error,history_normalized=True,posterior_normalized=True)
    new=scenarios([mid,doppler,spatial],local,weights,anchors)
    bank=np.concatenate([anchors,old,new],axis=1)
    obj,_,cov=objective(mid[:,None]+local[:,1::2],weights)
    ref=objective(center[:,None]+error[:,1::2],weights)[0]
    raw=obj.evaluate(bank/SQRT,False)
    alternate=ref.evaluate(bank/SQRT,False)
    pos=np.arange(len(history))[:,None]
    starts=np.argsort(-(.75*raw+.25*alternate),axis=1,kind='stable')[:,:12]
    polish=next(obj.trajectories(bank[pos,starts]/SQRT,[32],all_starts=True))[1]
    count=bank.shape[1]
    shortlist=np.concatenate([np.tile(np.arange(2),(len(history),1)),np.argsort(-raw,axis=1)[:,:20],
        np.argsort(-alternate,axis=1)[:,:20],np.tile(np.arange(count,count+12),(len(history),1))],axis=1)
    return np.concatenate([bank,polish],axis=1),shortlist,mid,local,cov,obj,ref


def scores(history,weights,pool,mid,local,cov,obj,ref,ranker,field):
    # Reflect scoring draws about the fitted mean, including skew and symmetric alternatives separately.
    reflected=objective(mid[:,None]-local[:,1::2],weights)[0]
    rows=[]
    for batch in np.array_split(np.arange(pool.shape[1]),12):
        beams=pool[:,batch]
        expected=obj.evaluate(beams/SQRT,False)
        alternate=ref.evaluate(beams/SQRT,False)
        rank=score_set(candidate_inputs(history,beams),mid,cov,weights,ranker)
        calibrated=evaluate_bank(field,history,mid,local,weights,beams)
        original=.25*(expected+alternate+rank+calibrated)
        symmetric=.5*(expected+reflected.evaluate(beams/SQRT,False))
        rows.append(np.stack([original,.5*original+.5*symmetric],axis=-1))
    return np.concatenate(rows,axis=1)


def run(seed):
    start=perf_counter();torch.set_num_threads(2)
    oldroot=SCENARIOS.parent
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz') as z:
        hist,weight,keys=(z[k] for k in ('history_norm','weights','ids'))
    with np.load(oldroot/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        np.testing.assert_array_equal(keys,z['ids']);old=z['beam']
    anchors=np.stack([load_beam(oldroot/f'{folder}/seed-{seed}/{method}.npz',keys) for folder,method in
                      [('coordinate-field','expanded-0.5'),('continuous','mixed')]],axis=1)
    replay=load_beam(SCENARIOS/f'seed-{seed}/mixed.npz',keys)
    joint=JointDirections(seed);dop=DopplerPoint(seed)
    ck=torch.load(CAL/f's8-t512/seed-{seed}/model.pt',map_location='cpu',weights_only=True)
    field=CalibratedRate(ck['channels']).eval();field.load_state_dict(ck['parameters'])
    ranker=Ranker(58).eval();ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',map_location='cpu',weights_only=True))
    issued={};values={};diagnostics=[];offset=0
    for route in load_routes('dev'):
        for fs in np.array_split(route.frames,10):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(keys[sl],[(route.map_id,route.route_id,f) for f in fs])
            x=hist[sl];w=weight[sl].astype(float);gain=np.sqrt(TX_POWER/route.noise_w)
            center,err=joint.posterior(x,noise_w=route.noise_w,normalized=True);center*=gain;err*=gain
            doppler=phase_align(dop(x,noise_w=route.noise_w,normalized=True)*gain,center)
            spatial=phase_align(predict_modes(x),center)
            bank,short,mid,local,cov,obj,ref=generate(x,w,center,err,doppler,spatial,old[sl],anchors[sl])
            criteria=scores(x,w,bank,mid,local,cov,obj,ref,ranker,field)
            pos=np.arange(len(x));pick={}
            for i,name in enumerate(('mixed','symmetry')):
                criterion=criteria[:,:,i]
                pick['short-'+name]=short[pos,criterion[pos[:,None],short].argmax(1)]
                pick['full-'+name]=criterion.argmax(1)
            # Post-decision verification, without supplying the target to the score or solver.
            truth=(rate(projections(route.h[fs].astype(complex),bank)/route.noise_w)*route.weights).sum(-1)
            verify=score_physical(route.h[fs],replay[sl],route.weights,route.noise_w)[1]
            np.testing.assert_allclose(verify,truth[pos,pick['short-mixed']],atol=2e-5,rtol=2e-7)
            for name,index in pick.items():
                issued.setdefault(name,[]).append(bank[pos,index]);values.setdefault(name,[]).append(truth[pos,index])
            best=truth.argmax(1)
            diagnostics.append(np.stack([(best[:,None]==short).any(1),truth.max(1),truth[pos[:,None],short].max(1),
                truth[pos,pick['full-mixed']],truth[pos,pick['short-mixed']]],axis=-1))
        print(seed,route.map_id,route.route_id,flush=True)
    assert offset==len(keys)==624
    out=OUT/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    rows={}
    for name,wsr in values.items():
        v=np.concatenate(wsr);rows[name]=aggregate(*keys[:,:2].T,v)
        save_npz(out/f'{name}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],wsr=v,beam=np.concatenate(issued[name]))
    diagnostic=np.concatenate(diagnostics)
    save_npz(out/'diagnostic.npz',ids=keys,oracle_in_shortlist=diagnostic[:,0],full_upper=diagnostic[:,1],short_upper=diagnostic[:,2])
    write_json(out/'summary.json',dict(seed=seed,frames=offset,rows=rows,seconds=perf_counter()-start,
               full_count=bank.shape[1],short_count=short.shape[1],fraction_best_retained=float(diagnostic[:,0].mean())))
    print(seed,{k:v['mean_wsr_bit_s_hz'] for k,v in rows.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    for seed in p.parse_args().seeds:run(seed)
