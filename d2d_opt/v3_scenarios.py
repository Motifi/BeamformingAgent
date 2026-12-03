"""Solve many possible joint next-frame channels and causally rank their physical beams."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import projections,rate,Ranker
from .v3_coordinate_field import evaluate_bank
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_doppler_api import DopplerPoint
from .v3_local_risk_api import recolor_innovations
from .v3_joint_calibration import OUT as CAL,CalibratedRate
from .v3_spatial_eval import BASE,MODEL,candidate_inputs,score_set
from .v3_spatial_modes import phase_align,predict_modes


OUT=BASE.parent/'optimization-v3/scenarios'
SQRT=np.sqrt(TX_POWER)


def scenarios(centers,innovations,weights,starts):
    # Even-numbered innovations choose the proposals, odd-numbered innovations score them.
    # Every world contains the complete channel matrix from a single training analogue.
    chunks=[]
    for center,amplitude in zip(centers,(.35,.85,1.4)):
        worlds=center[:,None]+amplitude*innovations[:,::2]
        b,draws=worlds.shape[:2]
        for group in np.array_split(np.arange(draws),4):
            h=worlds[:,group].reshape(-1,1,8,8,4)
            w=np.repeat(weights,len(group),axis=0)
            obj,_,_=objective(h,w)
            initial=np.repeat(starts/SQRT,len(group),axis=0)
            beam=next(obj.trajectories(initial,[40],all_starts=True))[1]
            chunks.append(beam.reshape(b,-1,8,4))
    return np.concatenate(chunks,axis=1)


def run(seed):
    started=perf_counter();torch.set_num_threads(2)
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz') as z:
        xall,weights,keys=[z[k] for k in ('history_norm','weights','ids')]
    root=OUT.parent
    with np.load(root/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        old=z['beam'];np.testing.assert_array_equal(keys,z['ids'])
    anchors=[]
    for sub in (f'coordinate-field/seed-{seed}/expanded-0.5.npz',f'continuous/seed-{seed}/mixed.npz'):
        with np.load(root/sub) as z:
            np.testing.assert_array_equal(keys,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1))
            anchors.append(z['beam'])
    anchors=np.stack(anchors,axis=1)
    joint=JointDirections(seed);doppler=DopplerPoint(seed)
    ck=torch.load(CAL/f's8-t512/seed-{seed}/model.pt',weights_only=True,map_location='cpu')
    field=CalibratedRate(ck['channels']).eval();field.load_state_dict(ck['parameters'])
    ranker=Ranker(58).eval();ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',weights_only=True,map_location='cpu'))
    out=OUT/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    values,issued={},{};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,10):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(keys[sl],[(r.map_id,r.route_id,f) for f in fs])
            x=xall[sl];wt=weights[sl].astype(float);gain=np.sqrt(TX_POWER/r.noise_w)
            original,err=joint.posterior(x,noise_w=r.noise_w,normalized=True);original*=gain;err*=gain
            dop=phase_align(doppler(x,noise_w=r.noise_w,normalized=True)*gain,original)
            spatial=phase_align(predict_modes(x),original)
            mid=.5*dop+.25*(original+spatial)
            local=recolor_innovations(x,mid,err,history_normalized=True,posterior_normalized=True)
            new=scenarios([mid,dop,spatial],local,wt,anchors[sl])
            bank=np.concatenate([anchors[sl],old[sl],new],axis=1)
            opt,_,cov=objective(mid[:,None]+local[:,1::2],wt)
            alt=objective(original[:,None]+err[:,1::2],wt)[0]
            raw=opt.evaluate(bank/SQRT,False)
            ref=alt.evaluate(bank/SQRT,False)
            initial=np.argsort(-(.75*raw+.25*ref),axis=1,kind='stable')[:,:12]
            pos=np.arange(len(x))[:,None]
            polish=next(opt.trajectories(bank[pos,initial]/SQRT,[32],all_starts=True))[1]
            # Keep the original two causal decisions and the best candidates under each independent criterion.
            keep=np.concatenate([np.tile(np.arange(2),(len(x),1)),np.argsort(-raw,axis=1)[:,:20],np.argsort(-ref,axis=1)[:,:20]],axis=1)
            shortlist=np.concatenate([bank[pos,keep],polish],axis=1)
            norm=shortlist/SQRT
            empirical=opt.evaluate(norm,False);ordinary=alt.evaluate(norm,False)
            score=score_set(candidate_inputs(x,shortlist),mid,cov,wt,ranker)
            calibration=evaluate_bank(field,x,mid,local,wt,shortlist)
            mixed=.25*(empirical+ordinary+score+calibration)
            choices=dict(anchor=np.zeros(len(x),int),empirical=empirical.argmax(1),
                         mixed=mixed.argmax(1),calibrated=(.5*(empirical+calibration)).argmax(1))
            # All output policies fixed before access to the actual next snapshot.
            for tag,i in choices.items():
                beam=shortlist[np.arange(len(x)),i]
                wsr=score_physical(r.h[fs],beam,r.weights,r.noise_w)[1]
                issued.setdefault(tag,[]).append(beam);values.setdefault(tag,[]).append(wsr)
            for tag,b in (('shortlist-upper',shortlist),('scenarios-upper',new),('all-upper',np.concatenate([bank,polish],axis=1))):
                score=(rate(projections(r.h[fs].astype(complex),b)/r.noise_w)*r.weights).sum(-1)
                values.setdefault(tag,[]).append(score.max(1))
        print('scenarios',seed,r.map_id,r.route_id,flush=True)
    assert offset==len(keys)==624
    rows={k:aggregate(*keys[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    for tag,w in issued.items():
        save_npz(out/f'{tag}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=np.concatenate(w),wsr=np.concatenate(values[tag]))
    write_json(out/'summary.json',dict(seed=seed,frames=offset,rows=rows,seconds=perf_counter()-started,
               scenarios=96,starts=2,updates=40,full_count=bank.shape[1]+polish.shape[1],shortlist=shortlist.shape[1]))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    for seed in p.parse_args().seeds:run(seed)
