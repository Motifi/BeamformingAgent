"""Evaluate explicit and per-transmitter null choices on the full registered development panel."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import load_routes
from .v3_direction_eval import objective
from .v3_coordinate_field import evaluate_bank,local_search
from .v3_joint_calibration import CalibratedRate,OUT as CAL
from .v3_spatial_eval import BASE,MODEL
from .v4_nulls import codebook,powers,world_sweeps,NODES

V3=ROOT/'results/optimization-v3';OUT=ROOT/'results/optimization-v4/nulls';SCALE=np.sqrt(TX_POWER)


def policy(history,weights,samples,anchors,calibrator):
    # Arrays carry only data obtained by the original causal LFM readout and its downstream estimators.
    book=codebook(samples,weights,anchors);p=powers(samples,book)
    selections=[];from_search=[]
    center=samples.mean(1);error=samples-center[:,None]
    for j in range(len(history)):
        empirical=local_search(p[j,:,1::4],weights[j],np.array([0,1]))
        rough=world_sweeps(p[j,:,::2],weights[j],np.arange(samples.shape[1]//2)%2)
        idx=np.concatenate([np.tile(np.array([[0],[1]]),(1,8)),empirical,rough],axis=0)
        selections.append(book[j,idx,NODES]);from_search.append(idx)
    combined=np.stack(selections);expected=objective(samples,weights)[0]
    raw=expected.evaluate(combined,False)
    physical=combined*SCALE
    learned=evaluate_bank(calibrator,history,center,error,weights,physical)
    mixed=(raw+learned)/2;pos=np.arange(len(history))
    starts=np.stack([combined[:,0],combined[:,1],combined[pos,raw.argmax(1)],combined[pos,mixed.argmax(1)]],axis=1)
    extra=next(expected.trajectories(starts,[128],all_starts=True))[1]
    pool=np.concatenate([physical,extra],axis=1)
    final_raw=np.concatenate([raw,expected.evaluate(extra/SCALE,False)],axis=1)
    final_learned=np.concatenate([learned,evaluate_bank(calibrator,history,center,error,weights,extra)],axis=1)
    scores=(final_raw+final_learned)/2
    chosen={'v3-anchor':np.zeros(len(pos),int),'independent-wmmse':np.ones(len(pos),int),
            'generated':mixed.argmax(1),'mixed':scores.argmax(1),'matched-wmmse':final_raw.argmax(1)}
    return book,pool,chosen,np.stack(from_search),scores,final_raw


def offline(truth,weights,book,pool,starts):
    power=powers(truth[:,None],book)[:,:,0];actual=powers(truth[:,None],pool/SCALE)[:,:,0]
    rates=lambda q:(np.log1p(q.diagonal(axis1=-2,axis2=-1)/(1+np.where(np.eye(8,dtype=bool),0,q).sum(-1)))*weights[:,None]).sum(-1)/np.log(2)
    fixed=rates(actual);reachable=[];indices=[]
    for j in range(len(book)):
        # Each of the nominal rows is itself a physically feasible codebook; add the best causal-search
        # combinations as starting choices for this separately labelled, future-informed diagnostic.
        more=starts[j,[0,1,*np.argsort(-fixed[j,:starts.shape[1]],kind='stable')[:3]]]
        # Build the power matrix of each composite initial beam from its independently chosen columns.
        extra=np.stack([np.stack([power[j,row[t],:,t] for t in NODES],axis=-1) for row in more])
        q=np.concatenate([power[j],extra],axis=0)[:,None]
        ix=local_search(q,weights[j],np.arange(len(book[j]),len(q)),passes=3)
        address=np.where(ix<len(book[j]),ix,more[(ix-len(book[j])).clip(0,len(more)-1),NODES[None]])
        field=np.stack([power[j,address[:,t],:,t] for t in NODES],axis=-1)
        gain=(np.log1p(field.diagonal(axis1=-2,axis2=-1)/(1+np.where(np.eye(8,dtype=bool),0,field).sum(-1)))*weights[j]).sum(-1)/np.log(2)
        idx=address[gain.argmax()];indices.append(idx);reachable.append(float(gain.max()))
    return fixed,np.asarray(reachable),np.stack(indices)


def causal_inputs(seed,receiver_local=False):
    past=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz'
    with np.load(past) as z:history,weights,ids=(z[k] for k in ('history_norm','weights','ids'))
    posterior=V3/f'doppler/scenario-control/seed-{seed}/posterior.npz';sources=[past,posterior]
    with np.load(posterior) as z:samples=z['samples'];np.testing.assert_array_equal(ids,z['ids'])
    prop=V3/'propagator';folder=prop if seed==0 else prop/f'seed-{seed}'
    variant=json.loads((prop/'fit.json').read_bytes())['selected'];centers=folder/'dev-centers.npz';sources.append(centers)
    with np.load(centers) as z:np.testing.assert_array_equal(ids,z['ids']);samples+= (z[variant]-z['base'])[:,None]
    if receiver_local:
        motion=OUT.parent/'motion'/f'seed-{seed}'/'dev-centers.npz'
        with np.load(motion) as z:
            np.testing.assert_array_equal(ids,z['ids'])
            samples+=(z['local']-z['base'])[:,None]
        sources.append(motion)
    anchors=[]
    for file in (V3/f'beam-blend/seed-{seed}/learned-polished.npz',prop/f'long/seed-{seed}/4096.npz'):
        with np.load(file) as z:
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ('map_id','route','frame')],axis=-1));anchors.append(z['beam']/SCALE)
        sources.append(file)
    anchors=np.stack(anchors,axis=1);ckfile=CAL/f's8-t512/seed-{seed}/model.pt';sources.append(ckfile)
    ck=torch.load(ckfile,map_location='cpu',weights_only=True);field=CalibratedRate(ck['channels']).eval();field.load_state_dict(ck['parameters'])
    return history,weights,ids,samples,anchors,field,sources


def run(seed,smoke=False,receiver_local=False):
    started=perf_counter();torch.set_num_threads(2)
    history,weights,ids,samples,anchors,field,sources=causal_inputs(seed,receiver_local)
    offset=0;values={};issued={};audit=[];hindsight=[];all_ids=[];all_scores=[];all_expected=[];pools=[]
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,13):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs]);wt=weights[sl].astype(float)
            book,pool,choice,indices,rank,posterior_value=policy(history[sl],wt,samples[sl],anchors[sl],field)
            # No send-frame channel was passed to policy. Use physical weights (not decoded weights) for all reference scores.
            w=np.broadcast_to(r.weights,(len(fs),8));h=r.h[fs].astype(complex)*np.sqrt(TX_POWER/r.noise_w)
            real,bound,idx=offline(h,w,book,pool,indices);pos=np.arange(len(fs))
            for name,i in choice.items():
                beam=pool[pos,i];v=score_physical(r.h[fs],beam,r.weights,r.noise_w)[1]
                np.testing.assert_allclose(real[pos,i],v,atol=1e-9,rtol=0)
                issued.setdefault(name,[]).append(beam);values.setdefault(name,[]).append(v)
            values.setdefault('explicit-upper',[]).append(real.max(1));values.setdefault('factorized-hindsight',[]).append(bound)
            offline_beam=book[pos[:,None],idx,NODES[None]]*SCALE
            verified=score_physical(r.h[fs],offline_beam,r.weights,r.noise_w)[1];np.testing.assert_allclose(verified,bound,rtol=1e-10)
            hindsight.append(offline_beam);all_ids.append(ids[sl]);all_scores.append(rank);all_expected.append(posterior_value);pools.append(pool)
            audit.append(float(np.max(abs((abs(pool)**2).sum(-1)-TX_POWER))))
            if smoke:break
        print('nulls',seed,r.map_id,r.route_id,flush=True)
        if smoke:break
    keys=np.concatenate(all_ids);assert smoke or offset==len(ids)==624
    config=('smoke' if smoke else 'full')+('-local' if receiver_local else '')
    out=OUT/config/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    rows={k:aggregate(*keys[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    for k,v in issued.items():save_npz(out/f'{k}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],wsr=np.concatenate(values[k]),beam=np.concatenate(v))
    save_npz(out/'bounds.npz',ids=keys,explicit=np.concatenate(values['explicit-upper']),reachable=np.concatenate(values['factorized-hindsight']),hindsight_beam=np.concatenate(hindsight))
    save_npz(out/'candidates.npz',ids=keys,beam=np.concatenate(pools),score=np.concatenate(all_scores),expected=np.concatenate(all_expected))
    write_json(out/'summary.json',dict(seed=seed,frames=len(keys),rows=rows,seconds=perf_counter()-started,per_tx=book.shape[1],explicit=pool.shape[1],
              max_power_error_w=max(audit),source_sha256={p.relative_to(ROOT).as_posix():file_digest(p) for p in sources}))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in rows.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--smoke',action='store_true')
    p.add_argument('--receiver-local',action='store_true')
    a=p.parse_args()
    for seed in a.seeds:run(seed,a.smoke,a.receiver_local)
