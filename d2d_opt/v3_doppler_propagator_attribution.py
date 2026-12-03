"""Decompose the dual-axis policy's issued true WSR versus its same-posterior long WMMSE."""
import argparse
import numpy as np

from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_attribution import cross_direction_correlation, powers
from .v3_doppler_propagator_long import OUT, PROPAGATOR
from .v3_doppler_tail_report import average_maps


def run(budget):
    routes=load_routes('dev')
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    truth=np.concatenate([r.h[r.frames] for r in routes])
    weight=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.array([r.noise_w for r in routes for f in r.frames])[:,None,None]
    rho=np.concatenate([cross_direction_correlation(r.h[r.frames-2], r.h[r.frames-1]) for r in routes])
    groups={'all':np.ones(len(ids),dtype=bool),'rho-at-least-.99':rho>=.99}
    records={key:{name:[] for name in ('mixed','control','signal','interference')} for key in groups}
    hashes=[]
    for seed in (0,1,2):
        folder=PROPAGATOR if seed==0 else PROPAGATOR/f'seed-{seed}'
        candidate=folder/'dev-scenarios-corrected.npz'
        control=OUT/f'seed-{seed}/{budget}.npz'
        with np.load(candidate) as c, np.load(control) as b:
            np.testing.assert_array_equal(ids,c['ids'])
            np.testing.assert_array_equal(ids,np.stack([b[k] for k in ('map_id','route','frame')],axis=1))
            cs,ci=powers(truth,c['mixed_beam'],noise)
            bs,bi=powers(truth,b['beam'],noise)
            rate=lambda s,i:(np.log2(1+s/(1+i))*weight).sum(-1)
            cc,bb,cb,bc=rate(cs,ci),rate(bs,bi),rate(cs,bi),rate(bs,ci)
            np.testing.assert_allclose(cc,c['mixed_wsr'],rtol=1e-10,atol=1e-8)
            np.testing.assert_allclose(bb,b['wsr'],rtol=1e-10,atol=1e-8)
        sig=.5*(cb-bb+cc-bc)
        interf=.5*(bc-bb+cc-cb)
        np.testing.assert_allclose(sig+interf,cc-bb,rtol=0,atol=2e-13)
        for key,sel in groups.items():
            for name,value in (('mixed',cc),('control',bb),('signal',sig),('interference',interf)):
                records[key][name].append(aggregate(ids[sel,0],ids[sel,1],value[sel])['map_wsr'])
        hashes.append({candidate.name:file_digest(candidate),control.name:file_digest(control)})
    slices={}
    for key,values in records.items():
        sel=groups[key]
        stats=paired_maps(values['mixed'],average_maps(values['control']))
        contribution={k:float(np.mean(list(average_maps(values[k]).values()))) for k in ('signal','interference')}
        np.testing.assert_allclose(sum(contribution.values()),stats['difference'],rtol=0,atol=1e-12)
        slices[key]=dict(frames=int(sel.sum()),routes=len(np.unique(ids[sel,:2],axis=0)),maps=len(np.unique(ids[sel,0])),
                         estimates=stats,contribution=contribution,seed_maps=values)
    write_json(OUT/f'attribution-{budget}.json',dict(budget=budget,slices=slices,hashes=hashes,
        method='Average the two replacement orders for on-frame signal and interference powers. The rho subset uses the two latest observed complete snapshots and the previous study threshold of 0.99.'))
    print({k:v['contribution'] for k,v in slices.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget',type=int,choices=(1024,2048,4096),required=True)
    run(parser.parse_args().budget)
