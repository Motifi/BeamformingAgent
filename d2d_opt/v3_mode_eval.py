"""Measure physical value of the learned orthogonal-mode forecast on frozen and newly generated beams."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import projections,rate
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective,propose
from .v3_mode_network import ModeNet,OUT,prediction
from .v3_spatial_eval import BASE,MODEL
from .v3_spatial_modes import phase_align


def run(seed,stride,steps):
    started=perf_counter()
    root=OUT/f's{stride}-t{steps}'/f'seed-{seed}'
    state=torch.load(root/'net.pt',map_location='cpu',weights_only=True)
    net=ModeNet(state['width']).eval();net.load_state_dict(state['state'])
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz') as z:
        keys=z['ids'];history=z['history_norm'];weights=z['weights']
    with np.load(OUT.parent/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        np.testing.assert_array_equal(keys,z['ids'])
        anchor=z['beam'];prior=z['mixed_rank']
    dirs=JointDirections(seed)
    offset=0;scores={};selections={}; errors={}
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,7):
            ix=slice(offset,offset+len(fs));offset=ix.stop
            np.testing.assert_array_equal(keys[ix],[(r.map_id,r.route_id,f) for f in fs])
            x=history[ix];w=weights[ix].astype(float)
            old,err=dirs.posterior(x,noise_w=r.noise_w,normalized=True)
            scale=np.sqrt(TX_POWER/r.noise_w);old*=scale;err*=scale
            changed=phase_align(prediction(x,net),old)
            mid=.5*(old+changed)
            a=propose(changed[:,None]+err[:,::2],w,20,6)
            b=propose(mid[:,None]+err[:,::2],w,20,6)
            options=np.concatenate([anchor[ix],a,b],axis=1)
            norm=options/np.sqrt(TX_POWER)
            physical=objective(old[:,None]+err[:,1::2],w)[0].evaluate(norm,False)
            proposed=objective(changed[:,None]+err[:,1::2],w)[0].evaluate(norm,False)
            blended=objective(mid[:,None]+err[:,1::2],w)[0].evaluate(norm,False)
            # New arms share the same empirical score; the existing 196-arm ranker is a separate comparator.
            n=anchor.shape[1];methods={}
            for name,s in (('old',physical),('learned',proposed),('blend',blended),('mixture',(physical+proposed+blended)/3)):
                methods[name]=s.argmax(1)
                methods['fixed-'+name]=s[:,:n].argmax(1)
            methods['reference']=prior[ix].argmax(1)
            # Test only how much the new point estimate can add to the previous fixed-bank scorer.
            methods['fixed-calibrated']=(.5*prior[ix]+.5*proposed[:,:n]).argmax(1)
            truth=r.h[fs].astype(complex)*scale
            for name,point in (('joint',old),('mode',changed),('blend',mid)):
                p=phase_align(point,truth)
                sizes=np.linalg.norm(truth,axis=-1)
                loss=1-abs((p.conj()*truth).sum(-1))**2/np.maximum((abs(p)**2).sum(-1)*sizes**2,1e-30)
                active=(sizes>1e-7)&~np.eye(8,dtype=bool)
                errors.setdefault(name,[]).append(loss[active])
            real=(rate(projections(truth,norm))*r.weights).sum(-1)
            for tag,i in methods.items():
                selections.setdefault(tag,[]).append(options[np.arange(len(fs)),i]);scores.setdefault(tag,[]).append(real[np.arange(len(fs)),i])
            scores.setdefault('upper',[]).append(real.max(-1))
    assert offset==len(keys)==624
    for tag,chunks in selections.items():
        save_npz(root/f'{tag}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=np.concatenate(chunks),wsr=np.concatenate(scores[tag]))
    metrics={tag:aggregate(*keys[:,:2].T,np.concatenate(chunks)) for tag,chunks in scores.items()}
    write_json(root/'dev.json',dict(seed=seed,frames=624,rows=metrics,
               direction_loss={k:float(np.concatenate(v).mean()) for k,v in errors.items()},seconds=perf_counter()-started))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],4) for k,v in metrics.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stride',type=int,default=4)
    p.add_argument('--steps',type=int,default=1024);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);a=p.parse_args()
    for seed in a.seeds:run(seed,a.stride,a.steps)
