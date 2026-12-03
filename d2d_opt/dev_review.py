"""Independently rescore complete development panels and group predeclared seeds."""
import json
from pathlib import Path
import numpy as np
from d2d_history.data import load_routes,PROTOCOL_ID
from d2d_history.baseline import aggregate,write_json
from d2d_history.statistics import paired_maps
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest

OUT=ROOT/'results/optimization-v2'
MODELS=OUT/'learned'
def read(path): return json.loads(path.read_bytes())

def rescore(path,rs):
    with np.load(path) as z:
        keys=list(zip(z['map_id'].astype(int),z['route'].astype(int),
                      z['frame' if 'frame' in z else 'send_frame'].astype(int)))
        w=z['beam']; saved=z['wsr']
    assert keys==[(r.map_id,r.route_id,int(f)) for r in rs for f in r.frames]
    offset=0
    rows=[];first=[];power=[]
    for r in rs:
        x=r.h[r.frames]
        v=w[offset:offset+len(x)]
        _,s,p=score_physical(x,v,r.weights,r.noise_w)
        _,s0,_=score_physical(x,np.broadcast_to(v[:1],v.shape),r.weights,r.noise_w)
        rows.extend(s); first.extend(s0); power.extend(p)
        offset+=len(x)
    np.testing.assert_allclose(rows,saved,rtol=2e-7,atol=3e-6)
    m,t,_=np.array(keys).T
    score=aggregate(m,t,np.array(rows))
    return dict(beam_file=path.relative_to(ROOT).as_posix(),file_sha256=file_digest(path),
        wsr=score['mean_wsr_bit_s_hz'],maps=score['map_wsr'],routes=score['route_wsr'],
        first=aggregate(m,t,np.array(first)),max_row_power_error_w=float(np.max(np.abs(np.array(power)-.0001))))

def main():
    lock=OUT/'confirmation/lock.json'
    if lock.is_file():
        # Recompute the registered selection rows without adding post-lock experiments.
        table=OUT/'dev-review.json'
        if file_digest(table)!=read(lock)['selection_table_sha256']:
            raise ValueError('Frozen development selection table changed')
        review=read(table);routes=load_routes('dev');seen={}
        def verify(row):
            path=row['beam_file']
            if path not in seen:seen[path]=rescore(ROOT/path,routes)
            if seen[path]!=row:raise ValueError('Changed development score or receipt '+path)
        for rows in review['controls'].values():
            for row in rows.values():verify(row)
        for group in review['groups'].values():
            for row in group['seeds'].values():verify(row)
        print(f'Verified {len(seen)} frozen development beam files without rewriting selection')
        return
    rs=load_routes('dev')
    controls={}
    def add(k,key,path):
        controls.setdefault(k,{})[key]=rescore(path,rs)
    for k in (1,4,8,16,24):
        p=ROOT/f'results/history-v1/baseline/k{k}/dev-beams.npz'
        if p.exists(): add(k,'registered',p)
    for p in sorted((OUT/'prediction').glob('k*/summary.json')):
        cfg=read(p)
        if (p.parent/'dev-beams.npz').exists() and cfg.get('dev_frames')==624:
            add(cfg['k'],p.parent.name,p.parent/'dev-beams.npz')
    for p in sorted((OUT/'portfolio').glob('*/summary-*.json')):
        s=read(p)
        if 'hidden' in p.parent.name or 'learned' in p.parent.name: continue
        for steps in s['results']:
            add(s['k'],p.parent.name+'-protected-'+steps,p.parent/f'beams-{steps}.npz')
    for p in sorted(OUT.glob('empirical-risk*/dev-*/summary.json')):
        s=read(p)
        for steps in s['methods']:
            kind='empirical-transfer-' if 'transfer' in p.parent.parent.name else 'empirical-'
            add(s.get('k',8),kind+p.parent.name+'-'+steps,p.parent/f'beams-{steps}.npz')
    best={k:max(pool,key=lambda key:pool[key]['wsr']) for k,pool in controls.items()}
    groups={}
    for p in sorted(MODELS.glob('*/seed-*/metrics.json')):
        conf=read(p.parent/'config.json')
        seed=conf['seed']
        k=int(conf['history'])
        key=p.parent.parent.name
        row=rescore(p.parent/'frames.npz',rs)
        np.testing.assert_allclose(row['wsr'],read(p)['wsr'],rtol=2e-7)
        groups.setdefault(key,dict(k=k,arguments=conf['arguments'],seeds={} ))['seeds'][seed]=row
    for p in sorted(OUT.glob('rank-transfer*/seed-*/n*/summary.json')):
        spec=read(p)
        group_name=spec.get('model_folder','hidden-fb-risk-t512')
        suffix='' if group_name=='hidden-fb-risk-t512' else group_name+'-'
        for arm in ('ranked','conditional'):
            key='hidden-rate-transfer-'+suffix+p.parent.name+'-'+arm
            row=rescore(p.parent/f'{arm}.npz',rs)
            native=read(MODELS/group_name/f"seed-{spec['seed']}/config.json")['arguments']
            groups.setdefault(key,dict(k=spec['k'],arguments=dict(context=native.get('context','lfm'),adapter=native.get('adapter','frozen'),steps=native['steps'],
                model_folder=group_name,extra_ranker_steps=512,posterior_draws=spec['draws'],refinement=spec['steps']),seeds={} ))['seeds'][spec['seed']]=row
    for p in sorted((OUT/'portfolio').glob('learned-k8-t512-s*/summary-64.json')):
        seed=int(p.parent.name.split('-s')[-1])
        for steps in read(p)['results']:
            key=f'hidden-t512-protected-mc64-i{steps}'
            row=rescore(p.parent/f'beams-{steps}.npz',rs)
            groups.setdefault(key,dict(k=8,arguments=dict(context='lfm',adapter='frozen',steps=512,
                posterior_draws=64,refinement=int(steps)),seeds={} ))['seeds'][seed]=row
    for key,g in groups.items():
        k=g['k']; pool=controls[k]; ordered=sorted(g['seeds'])
        byseed=[g['seeds'][i]['maps'] for i in ordered]
        delta=paired_maps(byseed,pool[best[k]]['maps'])
        g.update(seeds_evaluated=ordered,against=best[k],comparison=delta,
                 development_evidence=bool(ordered==[0,1,2] and delta['ci95'][0]>0 and
                    min(delta['seed_means'])>delta['baseline']))
    write_json(OUT/'dev-review.json',dict(protocol=PROTOCOL_ID,frames=624,holdout_evaluated=False,
               controls=controls,best_control=best,groups=groups,
               note='Strengthened causal controls include protected starts and any fully rescored empirical-risk solver. A development evidence flag alone never constitutes a formal lock.'))
    for k,v in best.items(): print('analytic',k,v,controls[k][v]['wsr'])
    for k,v in groups.items():
        g=v['comparison']; print(k,v['seeds_evaluated'],round(g['model'],4),round(g['gain_pct'],3),np.round(g['ci95'],3),v['development_evidence'])

if __name__=='__main__': main()
