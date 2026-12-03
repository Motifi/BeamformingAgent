"""Fit and evaluate local Doppler forecasts on the registered development panel."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from d2d_beamforming.simulation import ROOT
from d2d_history.baseline import aggregate, batch, digest, save_npz, solve_panel, write_json
from d2d_history.baseline_predictor import update_covariance, conditional_covariance
from d2d_history.baseline_refine import GRID, LARGE
from d2d_history.data import PROTOCOL_ID, load_routes
from d2d_history.spatial_diagnostic import errors, reference_beams
from d2d_history.statistics import paired_maps
from .predict_doppler import predict

OUT = ROOT/"results/optimization-v2/prediction"


def choices(k):
    orig = {4:3,8:6,16:10,24:16}[k]
    orders = sorted({k//2,orig,k-1})
    methods = [('ar',orig,.001)]
    for typ in ('ar','fb'):
        methods += [(typ,order,ridge) for order in orders for ridge in (1e-7,1e-5,.0001,.001)
                    if (typ,order,ridge) not in methods]
    methods += [('esprit',k//2+1,s,t,p) for s in (1,2,3) for t in (.0005,.003,.015,.05)
                for p in sorted({3, min(k-1,8)})]
    return methods


def rank_route(task):
    r,k,methods = task
    references = reference_beams()
    x = batch(r,k,r.frames)
    beam = np.stack([references[r.map_id,r.route_id,f-1] for f in r.frames])
    return [errors(predict(x,m),r.h[r.frames],beam,r.noise_w) for m in methods]


def screen(k,mode='screen'):
    dev = load_routes('dev')
    if mode=='multiscale':
        methods = [('multiscale',x,y) for x in (0.,.5,1.,2.) for y in (1e-5,.001)]
        methods += [('fb',k//2,1e-5 if k<16 else .0001)]
    elif mode=='recency':
        methods = [('fb',p,r,half) for p in range(2,min(k-1,9)+1)
                   for r in (1e-6,1e-5,.0001) for half in (1.5,4.)]
        methods += [('fb',p,r) for p in range(2,min(k-1,9)+1) for r in (1e-6,1e-5,.0001)]
    else:
        methods = choices(k)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(rank_route,((r,k,methods) for r in dev)))
    items = [dict(params=list(cfg),**{key:float(np.mean([row[i][key] for row in rows]))
                     for key in rows[0][i]}) for i,cfg in enumerate(methods)]
    items.sort(key=lambda r:r['interference_plus_noise_db_mae'])
    write_json(OUT/f'k{k}-{mode}.json',dict(protocol_id=PROTOCOL_ID,frames=624,predictors=items))
    print([(r['params'],round(r['interference_plus_noise_db_mae'],4),round(r['direction_loss'],6))
           for r in items[:10]],flush=True)


def train_stats(train,k,params):
    stats = dict(counts=np.zeros(10,int),sums=np.zeros((10,4,4),complex))
    for r in train:
        x=batch(r,k,r.frames)
        update_covariance(stats,x,predict(x,params),r.h[r.frames])
    return stats['sums']/np.maximum(stats['counts'],1)[:,None,None]


def panel(dev,k,params,groups):
    chunks=[]
    for r in dev:
        x=batch(r,k,r.frames)
        chunks.append(dict(map_id=np.full(len(x),r.map_id),route=np.full(len(x),r.route_id),
            frame=r.frames, mean=predict(x,params),covariance=conditional_covariance(x,groups),
            weights=np.broadcast_to(r.weights,(len(x),8)),noise_w=np.full(len(x),r.noise_w),
            truth=r.h[r.frames]))
    return {key:np.concatenate([part[key] for part in chunks]) for key in chunks[0]}


def solve_chunk(task):
    return solve_panel(*task)


def parallel_solve(data,inflation,budget):
    tasks=[({key:arr[i:i+12] for key,arr in data.items()},inflation,budget)
           for i in range(0,len(data['mean']),12)]
    with ProcessPoolExecutor(4) as pool:
        chunks=list(pool.map(solve_chunk,tasks))
    return {key:np.concatenate([part[key] for part in chunks]) for key in chunks[0]}


def confirm(k,params):
    start=perf_counter()
    ident='-'.join(map(str,params))
    folder=OUT/f'k{k}-{ident}'
    folder.mkdir(parents=True,exist_ok=True)
    training=load_routes('train')
    groups=train_stats(training,k,params)
    data=panel(load_routes('dev'),k,params,groups)
    idx=(data['frame']-25)%7==0
    sample={key:a[idx] for key,a in data.items()}
    grid=[]
    for mult in (.03125,.09375,.25):
        res=parallel_solve(sample,mult,GRID)
        grid.append(dict(inflation=mult,**aggregate(sample['map_id'],sample['route'],res['wsr'])))
    calibration=max(grid,key=lambda a:a['mean_wsr_bit_s_hz'])['inflation']
    save_npz(folder/'calibration.npz',covariance=groups,inflation=calibration)
    posterior={key:data[key] for key in ('map_id','route','frame','mean','weights','noise_w')}
    save_npz(folder/'dev-posterior.npz',protocol_id=PROTOCOL_ID,covariance=data['covariance']*calibration,**posterior)
    res=parallel_solve(data,calibration,LARGE)
    score=aggregate(data['map_id'],data['route'],res['wsr'])
    base=json.loads((ROOT/f'results/history-v1/baseline/k{k}/summary.json').read_bytes())
    diff=paired_maps([score['map_wsr']],base['map_wsr'])
    save_npz(folder/'dev-beams.npz',protocol_id=PROTOCOL_ID,**{key:data[key] for key in ('map_id','route','frame')},**res)
    write_json(folder/'summary.json',dict(protocol_id=PROTOCOL_ID,k=k,params=params,grid=grid,
        calibration=calibration,dev_frames=len(data['frame']),budget=LARGE,
        train_maps=len({r.map_id for r in training}),train_frames=sum(len(r.frames) for r in training),
        grid_budget=GRID,grid_frames=int(idx.sum()),calibration_sha256=digest(folder/'calibration.npz'),
        posterior_sha256=digest(folder/'dev-posterior.npz'),beam_sha256=digest(folder/'dev-beams.npz'),
        seconds=perf_counter()-start,paired_vs_registered=diff,**score))
    print(ident,score['mean_wsr_bit_s_hz'],diff['ci95'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('screen','multiscale','recency','confirm'))
    parser.add_argument('--k',type=int,choices=(4,8,16,24),default=8)
    parser.add_argument('--params',type=json.loads)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action!='confirm':
        screen(args.k, args.action)
    else:
        confirm(args.k,args.params)
