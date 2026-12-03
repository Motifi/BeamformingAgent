"""Trade off desired power and leakage on paths between two independently causal beams."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import projections,rate
from .v3_coordinate_field import evaluate_bank,local_search
from .v3_direction_eval import objective
from .v3_joint_calibration import OUT as CAL,CalibratedRate
from .v3_scenarios import OUT as SOURCE
from .v3_spatial_eval import BASE,MODEL

OUT=SOURCE.parent/'beam-blend'
POWER=np.sqrt(TX_POWER)


def line(control,model):
    overlap=(model.conj()*control).sum(-1,keepdims=True)
    phase=np.divide(overlap,abs(overlap),out=np.ones_like(overlap),where=abs(overlap)>0)
    a=control/POWER;b=model*phase/POWER
    alpha=np.array([-.25,0,.25,.5,.75,1.,1.25])[:,None,None]
    beam=(1-alpha)*a[:,None]+alpha*b[:,None]
    return POWER*beam/np.linalg.norm(beam,axis=-1,keepdims=True).clip(1e-15)


def run(seed,identity=False):
    started=perf_counter();torch.set_num_threads(2)
    ctl=SOURCE.parent/f'doppler/scenario-control/extended/seed-{seed}/winner-1024.npz'
    past=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz'
    with np.load(past) as z:x=z['history_norm'];ids=z['ids'];wt=z['weights'].astype(float)
    scenario=SOURCE/f'seed-{seed}/mixed.npz';output=OUT
    if identity:
        from .v3_identity_chain import MODEL as IDENTITY,OUT as IDENTITY_OUT
        id_file=BASE/('rank-transfer-'+IDENTITY)/f'seed-{seed}/hidden-decoded.npz'
        with np.load(id_file) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['history_norm'],x);np.testing.assert_array_equal(z['weights'],wt)
        # The joint scenario posterior and long WMMSE endpoint use only these identical decoded H and weights.
        # Learned mean/covariance and the entire model endpoint were recomputed using the identity encoder.
        scenario=IDENTITY_OUT/f'seed-{seed}/mixed.npz';output=IDENTITY_OUT/'blend'
    anchors=[]
    for path in (ctl,scenario):
        with np.load(path) as z:
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1));anchors.append(z['beam'])
    with np.load(SOURCE.parent/f'doppler/scenario-control/seed-{seed}/posterior.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);samples=z['samples']
    ck=torch.load(CAL/f's8-t512/seed-{seed}/model.pt',map_location='cpu',weights_only=True)
    field=CalibratedRate(ck['channels']).eval();field.load_state_dict(ck['parameters'])
    counts={};issued={};values={};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,10):
            sl=slice(offset,offset+len(fs));offset=sl.stop;w=wt[sl];worlds=samples[sl]
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            mean=worlds.mean(1);err=worlds-mean[:,None]
            bank=line(anchors[0][sl],anchors[1][sl]);pos=np.arange(len(fs));tx=np.arange(8)
            expected,_,_=objective(worlds,w)
            _,train_power=evaluate_bank(field,x[sl],mean,err,w,bank,return_power=True)
            scen=abs(np.einsum('bsrtp,bctp->bcsrt',worlds[:,3::4],bank/POWER,optimize=True))**2
            spawned=[]
            for j in pos:
                options=np.concatenate([local_search(p[j],w[j],np.array([1,3,5])) for p in (train_power,scen)])
                spawned.append(bank[j,options,tx[None,:]])
            pool=np.concatenate([bank,np.stack(spawned)],axis=1)
            raw=expected.evaluate(pool/POWER,False)
            cal=evaluate_bank(field,x[sl],mean,err,w,pool)
            selection=(raw+cal).argmax(1)
            starts=np.stack([pool[:,1],pool[:,5],pool[pos,raw.argmax(1)],pool[pos,selection]],axis=1)
            # The strong matched control can warm-start from both endpoints and the learned decision.
            polished=next(expected.trajectories(starts/POWER,[128],all_starts=True))[1]
            all_beams=np.concatenate([pool,polished],axis=1)
            score=expected.evaluate(polished/POWER,False);learn=evaluate_bank(field,x[sl],mean,err,w,polished)
            mixed=np.concatenate([.5*(raw+cal),.5*(score+learn)],axis=1)
            conditional=np.concatenate([raw,score],axis=1)
            choices={'wmmse-endpoint':np.full(len(fs),1),'model-endpoint':np.full(len(fs),5),
                     'midpoint':np.full(len(fs),3),'learned':selection,'learned-polished':mixed.argmax(1),
                     'matched-wmmse':conditional.argmax(1)}
            # Real send-frame CSI is accessed only after all feasible choices have been determined.
            for key,i in choices.items():
                b=all_beams[pos,i];issued.setdefault(key,[]).append(b)
                values.setdefault(key,[]).append(score_physical(r.h[fs],b,r.weights,r.noise_w)[1])
            actual=(rate(projections(r.h[fs].astype(complex),all_beams)/r.noise_w)*r.weights).sum(-1)
            values.setdefault('upper',[]).append(actual.max(1));counts['candidates']=all_beams.shape[1]
        print('blend',seed,r.map_id,r.route_id,flush=True)
    out=output/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True);assert len(ids)==offset==624
    rows={k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    for k,v in issued.items():save_npz(out/f'{k}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=np.concatenate(v),wsr=np.concatenate(values[k]))
    write_json(out/'summary.json',dict(seed=seed,frames=offset,rows=rows,identity=identity,seconds=perf_counter()-started,**counts))
    print(seed,{k:v['mean_wsr_bit_s_hz'] for k,v in rows.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);cli.add_argument('--identity',action='store_true')
    args=cli.parse_args()
    for seed in args.seeds:run(seed,args.identity)
