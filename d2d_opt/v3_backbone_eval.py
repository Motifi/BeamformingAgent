"""Compare frozen, adapted and bypassed 230M mode readouts on the same physical decisions."""
import argparse
from time import perf_counter
import numpy as np
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import load_routes
from .v3_backbone_modes import OUT
from .v3_spatial_eval import BASE,MODEL
from .v3_spatial_modes import phase_align
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective,propose
from .rate_rank import rate,projections


def evaluate(seed,contexts,steps):
    started=perf_counter()
    with np.load(OUT.parent/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        ids=z['ids'];bank=z['beam'];prior=z['mixed_rank']
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        hist=z['history_norm'];weights=z['weights']
    predictions={}
    for name in contexts:
        path=OUT/f'{name}-s4-t{steps}'/f'seed-{seed}'/'dev-point.npz'
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(ids,z['ids']);predictions[name]=z['point']
    joint=JointDirections(seed)
    values={name:{} for name in contexts};issued={name:{} for name in contexts};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,5):
            part=slice(offset,offset+len(fs));offset=part.stop
            np.testing.assert_array_equal(ids[part],[(r.map_id,r.route_id,int(f)) for f in fs])
            h=hist[part];wt=weights[part].astype(float);gain=np.sqrt(TX_POWER/r.noise_w)
            center,err=joint.posterior(h,noise_w=r.noise_w,normalized=True)
            center*=gain;err*=gain
            for name,forecast in predictions.items():
                changed=phase_align(forecast[part],center)
                mid=.5*(changed+center)
                novel=propose(mid[:,None]+err[:,::2],wt,24,6)
                opts=np.concatenate([bank[part],novel],axis=1)
                updated=objective(mid[:,None]+err[:,1::2],wt)[0].evaluate(opts/np.sqrt(TX_POWER),False)
                n=bank.shape[1]
                choices=dict(fixed=((prior[part]+updated[:,:n])*.5).argmax(1),
                             expanded=updated.argmax(1),new=updated[:,n:].argmax(1)+n)
                for tag,indices in choices.items():
                    w=opts[np.arange(len(fs)),indices]
                    v=score_physical(r.h[fs],w,r.weights,r.noise_w)[1]
                    values[name].setdefault(tag,[]).append(v);issued[name].setdefault(tag,[]).append(w)
                actual=(rate(projections(r.h[fs].astype(complex),opts)/r.noise_w)*r.weights).sum(-1)
                values[name].setdefault('upper',[]).append(actual.max(-1))
    assert offset==len(ids)==624
    for name,groups in values.items():
        root=OUT/f'{name}-s4-t{steps}'/f'seed-{seed}'
        rows={k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in groups.items()}
        for tag,chunks in issued[name].items():
            save_npz(root/f'dev-{tag}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=np.concatenate(chunks),wsr=np.concatenate(groups[tag]))
        write_json(root/'score.json',dict(seed=seed,context=name,steps=steps,frames=624,rows=rows,seconds_shared=perf_counter()-started,
                  comparison='Same v3 candidate bank and empirical solver. Only the forecast produced by the new mode encoder varies.'))
        print(seed,name,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--contexts',nargs='+',default=['identity','frozen','lora']);p.add_argument('--steps',type=int,default=512)
    a=p.parse_args()
    for seed in a.seeds:evaluate(seed,a.contexts,a.steps)
