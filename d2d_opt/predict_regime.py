"""Attribute receiver-level WSR gains to realized four-port interference rotation."""
import json
import sys

from .predict_study import OUT,ROOT,PROTOCOL_ID,aggregate,load_routes,write_json
from d2d_beamforming.simulation import panel
from d2d_beamforming.metrics import score_physical
from scripts.generate_studio_corpus import DEFAULT_STUDIO,random_buildings
import numpy as np


def run():
    dev=load_routes('dev')
    sys.path.insert(0,str(DEFAULT_STUDIO))
    cohort=panel('dev')
    geometry={str(m):random_buildings(m)[-1]==sha for (m,r,_),sha in
              zip(cohort.entries,cohort.geometry_hashes,strict=True) if r==0}
    meta=json.loads((OUT/'history.json').read_bytes())
    rates={}
    map_id=np.concatenate([np.full(len(r.frames),r.map_id) for r in dev])
    route_id=np.concatenate([np.full(len(r.frames),r.route_id) for r in dev])
    frames=np.concatenate([r.frames for r in dev])
    truth=np.concatenate([r.h[r.frames] for r in dev])
    prev=np.concatenate([r.h[r.frames-1] for r in dev]).astype(np.complex128)
    weights=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in dev])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in dev])
    for ks,name in meta['best_by_k'].items():
        k=int(ks)
        path=next(ROOT/r['path'] for r in meta['records'] if r['k']==k and r['name']==name)
        with np.load(path/'dev-beams.npz',allow_pickle=False) as b:
            for key,expected in [('map_id',map_id),('route',route_id),('frame',frames)]:
                np.testing.assert_array_equal(b[key],expected)
            rates[k]=score_physical(truth,b['beam'],weights,noise)[0]*weights
    truth=truth.astype(np.complex128)
    e0=(abs(prev)**2).sum(-1)
    e1=(abs(truth)**2).sum(-1)
    d=1-np.clip(abs((prev.conj()*truth).sum(-1))**2 / np.maximum(e0*e1,1e-90),0,1)
    # A new nonzero link counts as full directional change by convention.
    cross=~np.eye(8,dtype=bool)
    rotation=(d*e1*cross).sum(-1)/np.maximum((e1*cross).sum(-1),1e-50)
    edges=np.quantile(rotation,[.25,.5,.75])
    bucket=np.searchsorted(edges,rotation)
    by_pair={}
    for a,b in [(1,8),(1,16),(8,16),(16,24)]:
        delta=rates[b]-rates[a]
        full=aggregate(map_id,route_id,delta.sum(-1))['mean_wsr_bit_s_hz']
        rows=[]
        for j in range(4):
            mask=bucket==j
            rows.append(dict(receiver_frames=int(mask.sum()),
                        contribution_to_wsr=aggregate(map_id,route_id,(delta*mask).sum(-1))['mean_wsr_bit_s_hz'],
                        mean_weighted_rate_change_per_receiver=float(delta[mask].mean())))
        np.testing.assert_allclose(sum(row['contribution_to_wsr'] for row in rows),full)
        by_pair[f'{a}->{b}']=dict(total_wsr_gain=full,rotation_quartiles=rows)
    result=dict(protocol_id=PROTOCOL_ID,geometry_matches_random_building_generator=geometry,
              input_use='Realized rotations only partition scored receiver outcomes after inference.',
              rotation='For every receiver and frame, target cross-link power-weighted squared chordal distance from previous row to target row.',
              rotation_quartile_boundaries=edges.tolist(), selected_methods=meta['best_by_k'],pairs=by_pair)
    write_json(OUT/'direction-change-regimes.json',result)
    print(json.dumps({k:[round(v['contribution_to_wsr'],3) for v in p['rotation_quartiles']] for k,p in by_pair.items()}))


if __name__=='__main__':
    run()
