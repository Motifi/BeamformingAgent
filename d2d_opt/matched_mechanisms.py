"""Post-scoring attribution of a frozen model/control gap, at map and receiver level."""
import argparse
import json
import numpy as np
from d2d_history.data import load_routes
from d2d_history.baseline import aggregate,write_json
from d2d_history.statistics import paired_maps
from d2d_beamforming.simulation import ROOT
from .attribution import powers
from .dev_review import OUT

def run(name):
    d=json.loads((OUT/'dev-review.json').read_bytes()); g=d['groups'][name]
    if set(g['seeds'])!={'0','1','2'}:raise ValueError('Mechanism confirmation requires all three seeds')
    ctrl=d['controls'][str(g['k'])][g['against']]
    rs=load_routes('dev')
    ids,(s0,i0,wt)=powers(ROOT/ctrl['beam_file'],rs)
    masks=[];rx=np.arange(8)
    for r in rs:
        h0=r.h[r.frames-1].astype(complex);h1=r.h[r.frames].astype(complex)
        power=(abs(h1)**2).sum(-1);old=(abs(h0)**2).sum(-1)
        ov=abs((h1.conj()*h0).sum(-1))**2
        overlap=np.divide(ov,old*power,out=np.zeros_like(ov),where=(old*power)>0).clip(0,1)
        power[:,rx,rx]=0
        masks.append(((1-overlap)*power).sum(-1)/np.maximum(1e-60,power.sum(-1)))
    changes=np.concatenate(masks)
    # Equal counts with stable tie breaking. The future determines only offline strata.
    order=np.argsort(changes.ravel(),kind='stable')
    quartile=np.empty(changes.size,int);quartile[order]=np.arange(len(order))*4//len(order)
    quartile=quartile.reshape(changes.shape)
    baseline=wt*np.log2(1+s0/i0)
    rows=[]
    for seed in ('0','1','2'):
        _,(s,i,_) = powers(ROOT/g['seeds'][seed]['beam_file'],rs)
        after=wt*np.log2(1+s/i)
        signal=wt*np.log2(1+s/i0);denom=wt*np.log2(1+s0/i)
        delta=after-baseline
        signal_term=.5*(signal-baseline+after-denom)
        interference_term=.5*(denom-baseline+after-signal)
        row={tag:vals for tag,vals in dict(net=delta,desired=signal_term,
                 interference_plus_noise=interference_term).items()}
        rows.append(row)
    terms={key:np.mean([s[key] for s in rows],axis=0) for key in rows[0]}
    np.testing.assert_allclose(terms['net'],terms['desired']+terms['interference_plus_noise'],atol=1e-12)
    summed={key:aggregate(*ids,t.sum(-1)) for key,t in terms.items()}
    quart={j+1:{key:aggregate(*ids,(t*(quartile==j)).sum(-1)) for key,t in terms.items()} for j in range(4)}
    np.testing.assert_allclose(sum(p['net']['mean_wsr_bit_s_hz'] for p in quart.values()),g['comparison']['difference'],atol=1e-8)
    report=dict(candidate=name,k=g['k'],comparator=g['against'],seeds=[0,1,2],total=summed,by_quartile=quart,
        mean_frame_win_fraction=float((terms['net'].sum(-1)>0).mean()),maps_positive=sum(x>0 for x in summed['net']['map_wsr'].values()),
        order_statistic_cutpoints=[float(np.max(changes[quartile==j])) for j in range(3)],
        note='Offline equal-count receiver-frame strata use energy-weighted squared chordal change of interfering rows. Each entry is a contribution to whole-panel WSR, not an unweighted conditional mean. Signal and interference interact; both replacement orders receive equal weight.')
    folder=OUT/'mechanisms';folder.mkdir(exist_ok=True)
    write_json(folder/(name+'.json'),report)
    print(name,{k:v['mean_wsr_bit_s_hz'] for k,v in summed.items()},
          [v['net']['mean_wsr_bit_s_hz'] for v in quart.values()])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate');a=p.parse_args();run(a.candidate)
