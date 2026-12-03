"""Offline signal/interference decomposition on fixed causal development beams."""
import argparse
from pathlib import Path
import numpy as np
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes,PROTOCOL_ID
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest

def powers(path,rs):
    with np.load(path) as data:
        ids=data['map_id'].astype(int),data['route'].astype(int)
        fs=data['frame' if 'frame' in data else 'send_frame'].astype(int)
        beams=data['beam']
        stored=data['wsr']
    assert list(zip(*ids,fs))==[(r.map_id,r.route_id,f) for r in rs for f in r.frames]
    packets=[]
    start=0
    for r in rs:
        sl=slice(start,start+len(r.frames))
        h=r.h[r.frames].astype(np.complex128)
        _,s,_=score_physical(h,beams[sl],r.weights,r.noise_w)
        np.testing.assert_allclose(s,stored[sl],rtol=2e-7,atol=2e-6)
        p=abs(np.einsum('brtp,btp->brt',h,beams[sl].astype(np.complex128)))**2/r.noise_w
        useful=np.diagonal(p,axis1=-2,axis2=-1).copy()
        p[:,np.arange(8),np.arange(8)]=0.
        packets.append((useful,1+p.sum(-1),np.broadcast_to(r.weights,useful.shape)))
        start=sl.stop
    return ids,tuple(np.concatenate(t) for t in zip(*packets))

def rate(s,i,wt): return (np.log1p(s/i)*wt).sum(-1)/np.log(2.)

def run(old,new,out):
    routes=load_routes('dev')
    ids,(s1,i1,w)=powers(new,routes)
    rows=[]
    for path in old:
        _,(s0,i0,_)=powers(path,routes)
        a,c,d,b=rate(s0,i0,w),rate(s1,i0,w),rate(s0,i1,w),rate(s1,i1,w)
        # Mean over both replacement orders, so the nonlinear interaction is split equally.
        useful=(c-a+b-d)/2
        leakage=(d-a+b-c)/2
        np.testing.assert_allclose(useful+leakage,b-a,atol=1e-10)
        rows.append({k:aggregate(*ids,v) for k,v in dict(before=a,after=b,total=b-a,
            desired=useful,noise_plus_interference=leakage).items()})
    total={k:float(np.mean([r[k]['mean_wsr_bit_s_hz'] for r in rows])) for k in rows[0]}
    write_json(out,dict(protocol=PROTOCOL_ID,dev_frames=len(w),old_files={str(p):file_digest(p) for p in old},
        new_file={str(new):file_digest(new)},mean=total,per_comparison=rows,
        interpretation='Offline accounting on the same true H and two separately chosen causal beams. Intermediate hybrid rates are algebraic diagnostics, not deployable beams or identification of the causal effect of an architecture.'))
    print(total)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',type=Path,nargs='+',required=True)
    p.add_argument('--new',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.old,a.new,a.out)
