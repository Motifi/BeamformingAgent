"""Check raw-input model and empirical controller on one development route for a new K."""
import argparse
import json
from pathlib import Path

from .confirmation import BASE,DRY,ROOT,Control,Method,load_routes,route_beams,summarize,write_json
import numpy as np


def probe(k,rank):
    r=load_routes('dev')[0]
    folders=ROOT/BASE
    model=folders/'learned'/f'hidden-length-t512-k{k}'
    conf=json.loads((model/'seed-0/config.json').read_bytes())
    review=json.loads((folders/'dev-review.json').read_bytes())
    control_archive=ROOT/review['controls'][str(k)][review['best_control'][str(k)]]['beam_file']
    meta=json.loads((control_archive.parent/'summary.json').read_bytes())
    m=dict(k=k,head='native',steps=conf['arguments']['eval_refine'],model_folder=model.relative_to(ROOT).as_posix())
    method_archive=model/'seed-0/frames.npz'
    if rank:
        method_archive=folders/f'rank-transfer-{model.name}'/'seed-0'/rank/'ranked.npz'
        rank_spec=json.loads((method_archive.parent/'summary.json').read_bytes())
        m.update(head='ranked',steps=rank_spec['steps'],draws=rank_spec['draws'],multiple=rank_spec['multiple'],
                 rank_folder=(BASE/'rate-rank/s512-stride4').as_posix())
    ctrl=dict(k=k,solver='empirical',steps=int(control_archive.stem.split('-')[-1]),amplitude=meta['amplitude'],
          residual_table=(control_archive.parent.parent/'train-residuals.npz').relative_to(ROOT).as_posix(),
          posterior_folder=(BASE/f'prediction/k{k}-multiscale-2.0-1e-05-backtest-risk').as_posix())
    spec={'method':m,'control':ctrl};rows={}
    for role,policy,archive in [('control',Control(ctrl),control_archive),('0',Method(m,0),method_archive)]:
        beam=route_beams(r,spec,role,policy);data,sc=summarize([r],beam)
        with np.load(archive) as z:
            mask=(z['map_id']==r.map_id)&(z['route']==r.route_id)
            idx='frame' if 'frame' in z else 'send_frame'
            np.testing.assert_array_equal(z[idx][mask],r.frames)
            errors=abs(data['wsr']-z['wsr'][mask]);ref=z['wsr'][mask].mean()
        rows[role]=dict(replayed_wsr=sc['updated']['mean_wsr_bit_s_hz'],archived_wsr=float(ref),max_frame_wsr_error=float(errors.max()))
    path=DRY/f'probe-k{k}-{rank or "native"}.json';write_json(path,{'k':k,'route':[r.map_id,r.route_id],'frames':len(r.frames),'rows':rows})
    print(rows,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--k',type=int,required=True,choices=(16,24));p.add_argument('--rank')
    a=p.parse_args();probe(a.k,a.rank)
