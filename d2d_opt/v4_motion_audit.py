"""Check the fixed-panel predictor API, engineering-unit conversion and target-preserving context shuffle."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import batch,write_json
from d2d_history.data import load_routes
from .v3_beam_joint_bank import source
from .v4_motion import describe,shuffled
from .v4_motion_api import ReceiverMotion
from .v4_motion_study import OUT


def run():
    torch.set_num_threads(1);result=[];routes=load_routes('dev')
    for s in (0,1,2):
        x,ids,_,noise=source(s,'dev')
        with np.load(OUT/f'seed-{s}/dev-centers.npz') as data:
            np.testing.assert_array_equal(ids,data['ids']);prior=data['base'];expected=data['local'];expected_shared=data['shared'];other=data['shared-applied-shuffled']
        errors={};take=np.array([0,311,623]);g=np.sqrt(TX_POWER/noise[take])[:,None,None,None]
        for mode,target in [('local',expected),('shared',expected_shared)]:
            model=ReceiverMotion(s,mode=mode);torch.set_num_threads(1)
            prediction=np.concatenate([model.correct(x[i:i+8],prior[i:i+8]) for i in range(0,len(ids),8)])
            errors[mode+'_saved_center']=float(np.max(abs(prediction-target)/(1+abs(target))))
            np.testing.assert_allclose(prediction,target,rtol=1e-5,atol=2e-5)
            if mode=='shared':
                sh=model.correct(x[take],prior[take],context='shuffled')
                np.testing.assert_allclose(sh,other[take],rtol=1e-5,atol=2e-5)
            # Regenerate causal propagator + motion head directly from each observed CSI history.
            online=model(x[take],noise[take],normalized=True)*g
            errors[mode+'_online_vs_center']=float(np.max(abs(online-target[take])/(1+abs(target[take]))))
            np.testing.assert_allclose(online,target[take],rtol=3e-4,atol=2e-4)
            raw=[]
            for m,r,f in ids[take]:
                route=next(a for a in routes if a.map_id==m and a.route_id==r)
                raw.append(batch(route,24,np.array([f]))[0])
            raw=np.stack(raw);from_raw=model(raw,noise[take]);from_norm=model(raw*g[:,None],noise[take],normalized=True)
            errors[mode+'_physical_unit_equivalence']=float(np.max(abs(g*(from_raw-from_norm))))
            np.testing.assert_allclose(from_raw,from_norm,rtol=1e-8,atol=1e-14)
        # Change the query link's own observed CSI while leaving the other seven intact.
        # That link's pooled state must be independent of its own observations.
        h=x[take].copy();_,original,_,_,_=describe(h,prior[take]);h[:,:,1,3]*=np.exp(1j*np.linspace(0,1,24))[None,:,None]
        _,edited,_,_,_=describe(h,prior[take]);np.testing.assert_array_equal(edited[:,1,3],original[:,1,3])
        np.testing.assert_array_equal(shuffled(original)[:,1,3],original[:,6,0])
        result.append(dict(seed=s,frames=len(ids),online_frame_ids=ids[take].tolist(),errors=errors))
    write_json(OUT/'inference-audit.json',dict(seeds=result,exclude_query_from_context=True,same_frame_other_receiver_only=True,
        physical_units='Input may be unnormalized raw CSI or normalized H*sqrt(0.0001/noise). The direct API returns physical CSI.'))
    print(result,flush=True)


if __name__=='__main__':run()
