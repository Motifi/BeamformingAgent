"""Expand the learned candidate list using causal, per-transmitter discrete updates."""
import argparse
import numpy as np
import torch
from d2d_beamforming.simulation import ROOT,TX_POWER
from d2d_beamforming.metrics import score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .rank_refine import Objective
from .rate_rank import Ranker,candidates
OUT=ROOT/'results/optimization-v2'

def pool(w,order,n):
    """Mix high conditional utility with differing per-Tx beam directions."""
    arr=w[torch.arange(len(w))[:,None],order[:,:min(w.shape[1],48)]]
    keep=[arr[:,0]]
    # Lowest squared angular overlap diversifies the upper-ranked candidate list.
    similarity=torch.zeros_like(arr[...,0].real)
    idx=torch.arange(len(w))[:,None];tx=torch.arange(8)[None,:]
    for j in range(1,n):
        sim=(arr.conj()*keep[-1][:,None]).sum(-1).abs().square()
        similarity=torch.maximum(similarity,sim)
        if j%2: keep.append(arr[:,j//2+1])
        else: keep.append(arr[idx,similarity.argmin(1),tx])
    return torch.stack(keep,dim=1)

def run(model,seed,sweeps,matched,options,refine):
    loc='rank-transfer' if model=='hidden-fb-risk-t512' else 'rank-transfer-'+model
    with np.load(OUT/loc/f'seed-{seed}/hidden-decoded.npz') as d:
        x,mu,cov,wt,ids=[d[s] for s in ('history_norm','mean_norm','cov_norm','weights','ids')]
    k=x.shape[1]
    folder=OUT/(f'rate-rank-latest{k}' if matched else 'rate-rank')/'s512-stride4'/f'seed-{seed}'
    net=Ranker(58).eval();net.load_state_dict(torch.load(folder/'ranker.pt',weights_only=True,map_location='cpu'))
    steps=list(range(sweeps+1))
    score={s:[] for s in steps};upper=[];upper_joint=[];offset=0
    for r in load_routes('dev'):
        for frames in np.array_split(r.frames,5):
            sl=slice(offset,offset+len(frames));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,int(f)) for f in frames])
            m,c=mu[sl].astype(complex),cov[sl].astype(complex)
            v,f,e=candidates(x[sl],wt[sl].astype(float),TX_POWER,None,None,False,decoded=(m,c),
                             steps=refine,n_draws=32,alternatives=True)
            obj=Objective(x[sl],m,c,wt[sl],net,1.)
            vals=net(torch.from_numpy(f),torch.from_numpy(e)).double()*torch.from_numpy(wt[sl])[:,None]
            order=vals.sum(-1).argsort(1,descending=True)
            v=torch.from_numpy(v/np.sqrt(TX_POWER))
            bank=pool(v,order,options)
            win=v[torch.arange(len(v)),order[:,0]]
            considered=[v]
            for s in steps:
                if s:
                    tx_order=range(8) if s%2 else range(7,-1,-1)
                    for j in tx_order:
                        arms=win[:,None].repeat(1,options+1,1,1)
                        arms[:,1:,j]=bank[:,:,j]
                        win=arms[torch.arange(len(win)),obj.value(arms).argmax(1)]
                        considered.append(arms)
                physical=win.numpy()*np.sqrt(TX_POWER)
                real=score_physical(r.h[frames],physical,r.weights,r.noise_w)[1]
                score[s].append((real,physical))
            # All proposals and decisions are now frozen. H[f] is used only below.
            oracle=[]
            for arm in considered:
                h=r.h[frames].astype(complex)
                p=abs(np.einsum('brtp,bktp->bkrt',h,arm.numpy()))**2*(TX_POWER/r.noise_w)
                sig=p.diagonal(axis1=-2,axis2=-1).copy()
                p[...,np.arange(8),np.arange(8)]=0
                oracle.append((np.log2(1+sig/(1+p.sum(-1)))*r.weights).sum(-1).max(1))
            upper_joint.extend(oracle[0]);upper.extend(np.max(oracle,axis=0))
    dest=OUT/'coordinate'/model/f'seed-{seed}'/f'r{refine}-p{options}-s{sweeps}-matched{int(matched)}'
    dest.mkdir(exist_ok=True,parents=True);results={}
    for s in steps:
        actual,w=[np.concatenate(p) for p in zip(*score[s])]
        save_npz(dest/f'beams-{s}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],wsr=actual,beam=w)
        results[s]=aggregate(*ids[:,:2].T,actual)
    paired=paired_maps([results[sweeps]['map_wsr']],results[0]['map_wsr'])
    write_json(dest/'summary.json',dict(k=k,seed=seed,source_model=model,matched_ranker=matched,
        steps=refine,options=options,sweeps=sweeps,results=results,paired=paired,
        fixed_list_after_scoring_bound=aggregate(*ids[:,:2].T,np.array(upper_joint)),
        expanded_list_after_scoring_bound=aggregate(*ids[:,:2].T,np.array(upper))))
    print(model,seed,[results[s]['mean_wsr_bit_s_hz'] for s in steps],paired['ci95'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='hidden-fb-risk-t512');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--sweeps',type=int,default=2);p.add_argument('--options',type=int,default=16)
    p.add_argument('--matched',action='store_true');p.add_argument('--refine',type=int,default=12)
    a=p.parse_args();torch.set_num_threads(2)
    with torch.inference_mode():run(a.model,a.seed,a.sweeps,a.matched,a.options,a.refine)
