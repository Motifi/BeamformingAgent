"""Physically rescore available motion posteriors and paired whole development maps."""
import argparse
import json
from pathlib import Path

import numpy as np
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .propagator_study import OUT as PRIOR,directional_loss
from .v4_motion_study import OUT,load
from .v4_motion_wmmse import CASES


def mean(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def reduce_forecast(data,beam,mu):
    ids=data['ids'];top=data['top'];mask=(top[...,None]==np.arange(8))&data['valid'];size=np.maximum(mask.sum((1,2)),1)
    directional=directional_loss(mu,data['truth'])
    db=lambda q:10*np.log10(1+abs(np.einsum('brtp,btp->brt',q,beam/np.sqrt(TX_POWER)))**2)
    projection=abs(db(mu)-db(data['truth']))
    values={'strongest_direction':(directional*mask).sum((1,2))/size,'strongest_leakage_db':(projection*mask).sum((1,2))/size}
    return {k:aggregate(ids[:,0],ids[:,1],v)['map_wsr'] for k,v in values.items()}


def run(forecasts_only):
    routes=load_routes('dev');ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames]);actual=np.concatenate([r.h[r.frames] for r in routes]);wt=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes]);noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes]);sums={};rates={};costs={};hashes={};conditions={}
    for seed in range(3):
        d=load('dev',seed);np.testing.assert_array_equal(ids,d['ids'])
        with np.load(PRIOR/f'long/seed-{seed}/4096.npz') as z:beam=z['beam']
        panels=[('pooled',OUT/f'seed-{seed}/dev-centers.npz'),('synchronous',OUT/f'synchronous/seed-{seed}/dev-centers.npz')]
        for name,f in panels:
            if not f.exists():continue
            hashes[str(f.relative_to(OUT))]=file_digest(f)
            with np.load(f) as z:
                np.testing.assert_array_equal(ids,z['ids'])
                for mode in z.files:
                    if mode=='ids':continue
                    errors=reduce_forecast(d,beam,z[mode]);tag=f'{name}/{mode}'
                    for metric,row in errors.items():sums.setdefault(metric,{}).setdefault(tag,[]).append(row)
        if forecasts_only:continue
        for case in CASES:
            folder=OUT/f'seed-{seed}/wmmse'/case
            v=json.loads((folder/'summary.json').read_bytes());costs.setdefault(case,[]).append(v['wall_seconds'])
            for step in (0,64,256,1024):
                f=folder/f'{step}.npz';hashes[str(f.relative_to(OUT))]=file_digest(f)
                with np.load(f) as z:
                    np.testing.assert_array_equal(ids,np.stack([z[j] for j in ('map_id','route','frame')],axis=1))
                    real=score_physical(actual,z['beam'],wt,noise)[1];np.testing.assert_allclose(real,z['wsr'],rtol=1e-10,atol=1e-8)
                    c=z['conditional']
                row=aggregate(ids[:,0],ids[:,1],real)['map_wsr'];rates.setdefault(str(step),{}).setdefault(case,[]).append(row)
                conditions.setdefault(str(step),{}).setdefault(case,[]).append(aggregate(ids[:,0],ids[:,1],c)['map_wsr'])
    comparisons=[('pooled/base','pooled/local'),('pooled/base','pooled/shared'),('pooled/local','pooled/shared'),
                 ('pooled/shared-applied-shuffled','pooled/shared'),('pooled/shuffled','pooled/shared'),
                 ('synchronous/base','synchronous/local'),('synchronous/local','synchronous/matched'),
                 ('synchronous/matched-applied-scrambled','synchronous/matched'),('synchronous/scrambled','synchronous/matched')]
    diag={};absolute={}
    for metric,table in sums.items():
        absolute[metric]={k:float(np.mean(list(mean(v).values()))) for k,v in table.items() if len(v)==3}
        diag[metric]={f'{ref} minus {candidate}':paired_maps(table[ref],mean(table[candidate])) for ref,candidate in comparisons
                      if len(table.get(ref,[]))==3 and len(table.get(candidate,[]))==3}
    physical={};absolute_ws={};best={};convergence={};chosen_pairs={}
    for step,table in rates.items():
        absolute_ws[step]={k:float(np.mean(list(mean(v).values()))) for k,v in table.items()}
        physical[step]={f'{method} minus {ref}':paired_maps(table[method],mean(table[ref])) for method,ref in (
            ('shared','base'),('local','base'),('shared','local'),('shared','shared-applied-shuffled'),('shared','shuffled'))}
    if rates:
        for c in CASES:
            mark=max(absolute_ws,key=lambda v:absolute_ws[v][c]);best[c]={'mark':int(mark),'real':absolute_ws[mark][c]}
            convergence[c]={f'{b}_minus_{a}':paired_maps(rates[b][c],mean(rates[a][c])) for a,b in [('0','64'),('64','256'),('256','1024')]}
        for a,b in [('local','base'),('shared','local'),('shared','shared-applied-shuffled'),('shared','shuffled')]:
            chosen_pairs[a+' minus '+b]=paired_maps(rates[str(best[a]['mark'])][a],mean(rates[str(best[b]['mark'])][b]))
    result=dict(split='dev',frames=len(ids),seeds=[0,1,2],metric_definition='Lower strongest direction loss and lower strongest leakage dB MAE are better; strongest cross link picked independently for each receiver by latest observed row norm.',
        absolute_error=absolute,paired_error_reduction=diag,error_seed_maps=sums,actual_wsr=absolute_ws,paired_wsr=physical,wsr_seed_maps=rates,best_tested_budget=best,
        paired_dev_chosen_budgets=chosen_pairs,convergence_true_wsr=convergence,
        conditional_wsr={s:{c:float(np.mean(list(mean(r).values()))) for c,r in by.items()} for s,by in conditions.items()},wall_seconds=costs,hashes=hashes)
    write_json(OUT/('forecast-report.json' if forecasts_only else 'paired.json'),result)
    print(absolute,absolute_ws,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--forecasts-only',action='store_true');run(p.parse_args().forecasts_only)
