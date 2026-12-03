"""Use calibrated per-link powers to coordinate-search full-power beam codebooks."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker,rate,projections
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective
from .v3_joint_calibration import CalibratedRate,packed_inputs,OUT as CAL
from .v3_spatial_eval import BASE,MODEL,candidate_inputs,score_set
from .v3_spatial_modes import predict_modes,phase_align


OUT=BASE.parent/'optimization-v3/coordinate-field'
SQRT_P=np.sqrt(TX_POWER)
TX=np.arange(8)


def local_search(powers,weights,starts,passes=2):
    """powers[candidate,scenario,Rx,Tx] factors over Tx, including after recombination."""
    indices=np.repeat(starts[:,None],8,axis=1)
    record=[indices.copy()]
    current=np.stack([powers[indices[:,t],:,:,t] for t in TX],axis=-1)
    for iteration in range(passes):
        for t in (TX if iteration%2==0 else TX[::-1]):
            desired=current.diagonal(axis1=-2,axis2=-1)
            cross=current.copy()
            cross[...,TX,TX]=0
            # Compute other transmitters' interference directly, avoiding large subtractive cancellation.
            cross[...,t]=0
            other=1+cross.sum(-1)
            option=powers[:,:,:,t]
            leak=option.copy()
            leak[...,t]=0
            signal=np.broadcast_to(desired[:,None],(len(starts),*option.shape)).copy()
            signal[...,t]=option[None,:,:,t]
            candidate_value=(np.log1p(signal/(other[:,None]+leak[None]))*weights).sum(-1).mean(-1)
            best=candidate_value.argmax(-1)
            current[...,t]=option[best]
            indices[:,t]=best
            record.append(indices.copy())
    return np.concatenate(record)


def evaluate_bank(model,x,point,err,weights,beams,return_power=False):
    features,draws=packed_inputs(x,point,err,weights,beams)
    t=torch.from_numpy(features);s=torch.from_numpy(draws)
    with torch.inference_mode():
        rates,_=model(t,s)
        score=(rates.numpy()*weights[:,None]).sum(-1)
        if return_power:
            adjusted,_=model.link_distribution(t,s)
            return score,torch.expm1(adjusted).numpy().astype(float)
    return score


def run(seed):
    started=perf_counter();torch.set_num_threads(2)
    src=OUT.parent/f'mixed-solver/seed-{seed}/candidates.npz'
    with np.load(src,allow_pickle=False) as z:
        old=z['beam'];ids=z['ids'];prior=z['mixed_rank']
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(ids,z['ids'])
        h,cov,wt=[z[k] for k in ('history_norm','cov_norm','weights')]
    joint=JointDirections(seed)
    state=torch.load(CAL/f's8-t512/seed-{seed}/model.pt',map_location='cpu',weights_only=True)
    model=CalibratedRate(state['channels']).eval();model.load_state_dict(state['parameters'])
    ranker=Ranker(58).eval()
    ranker.load_state_dict(torch.load(BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt',map_location='cpu',weights_only=True))
    out=OUT/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    rows,outputs={},{};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,13):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            x=h[sl];weights=wt[sl].astype(float);bank=old[sl];existing=prior[sl]
            point,err=joint.posterior(x,noise_w=r.noise_w,normalized=True)
            gain=np.sqrt(TX_POWER/r.noise_w);point*=gain;err*=gain
            spatial=phase_align(predict_modes(x),point)
            mid=.5*(spatial+point)
            primary,calpower=evaluate_bank(model,x,mid,err,weights,bank,return_power=True)
            raw=np.abs(np.einsum('bsrtp,bctp->bcsrt',mid[:,None]+err[:,3::4],bank/SQRT_P,optimize=True))**2
            generated=[]
            for j in range(len(fs)):
                seed_scores=.5*(existing[j]+primary[j])
                # Keep the former decision and three independent high-ranked starts.
                starts=np.r_[existing[j].argmax(),np.argsort(-seed_scores,kind='stable')[:3]]
                learned=local_search(calpower[j],weights[j],starts)
                ordinary=local_search(raw[j],weights[j],starts)
                choices=np.concatenate([learned,ordinary])
                generated.append(bank[j,choices,TX[None,:]])
            new=np.stack(generated)
            empirical=objective(point[:,None]+err[:,1::2],weights)[0].evaluate(new/SQRT_P,False)
            blended=objective(mid[:,None]+err[:,1::2],weights)[0].evaluate(new/SQRT_P,False)
            inputs=candidate_inputs(x,new)
            spatial_rate=score_set(inputs,spatial,cov[sl].astype(complex),weights,ranker)
            base_rate=score_set(inputs,point,cov[sl].astype(complex),weights,ranker)
            newprior=(empirical+blended+spatial_rate+base_rate)/4
            newfield=evaluate_bank(model,x,mid,err,weights,new)
            combined=np.concatenate([bank,new],axis=1)
            before=np.concatenate([existing,newprior],axis=1)
            learned=np.concatenate([primary,newfield],axis=1)
            strategies={}
            for fraction in (0.,.25,.5,1.):
                mix=(1-fraction)*before+fraction*learned
                strategies[f'fixed-{fraction:g}']=mix[:,:bank.shape[1]].argmax(1)
                strategies[f'expanded-{fraction:g}']=mix.argmax(1)
            # Remaining reads are offline physical checks on the options fixed above.
            true=(rate(projections(r.h[fs].astype(complex),combined)/r.noise_w)*r.weights).sum(-1)
            for label,index in strategies.items():
                beam=combined[np.arange(len(fs)),index]
                physical=score_physical(r.h[fs],beam,r.weights,r.noise_w)[1]
                np.testing.assert_allclose(true[np.arange(len(fs)),index],physical,rtol=1e-11)
                rows.setdefault(label,[]).append(physical);outputs.setdefault(label,[]).append(beam)
            rows.setdefault('fixed-upper',[]).append(true[:,:bank.shape[1]].max(-1))
            rows.setdefault('expanded-upper',[]).append(true.max(-1))
        print('coordinates',seed,r.map_id,r.route_id,flush=True)
    assert offset==len(ids)==624
    stats={tag:aggregate(*ids[:,:2].T,np.concatenate(scores)) for tag,scores in rows.items()}
    for tag,beam in outputs.items():
        save_npz(out/f'{tag}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=np.concatenate(beam),wsr=np.concatenate(rows[tag]))
    write_json(out/'summary.json',dict(seed=seed,frames=len(ids),old=old.shape[1],expanded=combined.shape[1],
               steps='2 coordinate sweeps, 4 starts, calibrated and joint sample powers',rows=stats,seconds=perf_counter()-started))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in stats.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    for seed in p.parse_args().seeds:run(seed)
