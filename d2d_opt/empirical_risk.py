"""Use train-only conditional empirical error vectors for causal joint beam selection."""
import argparse
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from d2d_history.data import load_routes,PROTOCOL_ID
from d2d_history.baseline import batch,aggregate,write_json,save_npz
from d2d_history.statistics import paired_maps
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from .predict_risk import conditioning,phase_residual
from .predict_doppler import predict
from .portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional
import json

PARAMS=('fb',4,1e-5)
K=8
TRANSFER=None
BASE=ROOT/'results/optimization-v2/prediction/k8-fb-4-1e-05-backtest-risk'
OUT=ROOT/'results/optimization-v2/empirical-risk'

def coordinate(x):
    group,ramp,scale=conditioning(x,PARAMS)
    if TRANSFER is None:
        pred=predict(x,PARAMS)
    else:
        from .predict_transfer import design,correction
        pred,g,r,root,X=design(x)
        np.testing.assert_array_equal(group,g)
        pred=pred+TRANSFER['beta']*correction(X,g,TRANSFER['coef'],r,root)
    z=pred*ramp.conj()
    # Row phase is physically unobservable. Use the most energetic deramped port as anchor.
    anchor=np.take_along_axis(z,np.abs(z).argmax(-1)[...,None],axis=-1)
    transform=ramp*np.exp(1j*np.angle(anchor))*np.sqrt(scale)[...,None]
    return pred,group,transform,scale

def fit():
    pools=[[] for _ in range(60)]
    for r in load_routes('train'):
        x=batch(r,K,r.frames)
        p,g,t,s=coordinate(x)
        err=phase_residual(p,r.h[r.frames])
        v=err*t.conj()/np.maximum(s[...,None],1e-35)
        for j in np.unique(g):
            mask=(g==j)&(s>1e-35)
            if np.any(mask): pools[j].append(v[mask].astype(np.complex64))
    pools=[np.concatenate(l) if l else np.empty((0,4),np.complex64) for l in pools]
    counts=np.array([len(l) for l in pools])
    table=[]
    for j,v in enumerate(pools):
        if len(v)<16: v=np.concatenate(pools[j//6*6:(j//6+1)*6])
        v=v[np.argsort(np.linalg.norm(v,axis=-1),kind='stable')]
        table.append(v[np.minimum(len(v)-1,((.5+np.arange(4096))*len(v)/4096).astype(int))])
    save_npz(OUT/'train-residuals.npz',counts=counts,residual=np.stack(table),params=str(PARAMS))

def run(factor,steps,draw_count,screen):
    start=perf_counter()
    residual_file=OUT/'train-residuals.npz'
    with np.load(residual_file) as d: table=d['residual']
    with np.load(BASE/'dev-beams.npz') as d: reference=d['beam']; keys=np.stack([d[s] for s in ('map_id','route','frame')],axis=-1)
    ref=json.loads((BASE/'summary.json').read_bytes())
    u=qmc.Sobol(64,scramble=True,seed=71032).random_base2(int(np.log2(draw_count))).reshape(draw_count,8,8)
    uid=(u*table.shape[1]).astype(int)
    assert len(uid)==draw_count
    records={s:[] for s in steps}
    selected=[]
    pos=0
    for r in load_routes('dev'):
        ix=np.arange(pos,pos+len(r.frames))
        np.testing.assert_array_equal(keys[ix],[(r.map_id,r.route_id,i) for i in r.frames])
        pos+=len(ix)
        if screen: ix=ix[(r.frames-25)%7==0]
        selected.extend(ix)
        for idx in np.array_split(ix,max(1,int(np.ceil(len(ix)/10)))):
            frames=keys[idx,2]
            x=batch(r,K,frames)
            p,g,t,scale=coordinate(x)
            gain=np.sqrt(TX_POWER/r.noise_w)
            err=table[g[:,None],uid[None]]*t[:,None]*gain*factor
            h=p[:,None]*gain+err
            mu=h.mean(1)
            delta=h-mu[:,None]
            cov=np.einsum('bsrti,bsrtj->brtij',delta.conj(),delta,optimize=True)/len(u)
            wt=np.tile(r.weights,(len(x),1))
            obj=ConditionalObjective(mu,cov,wt,len(u),samples=h)
            w=top_candidates(obj,protected_candidates(mu,cov,wt),4)
            w=np.concatenate((w,conventional(mu),reference[idx,None]/np.sqrt(TX_POWER)),axis=1)
            for s,v,cond in obj.trajectories(w,steps):
                # Truth is used only after the candidate has been fixed for each frame.
                _,real,_=score_physical(r.h[frames],v,r.weights,r.noise_w)
                records[s].append((v,cond,real))
    tag=f'{("screen" if screen else "dev")}-scale{factor:g}-n{len(u)}-steps{max(steps)}'
    out=OUT/tag
    out.mkdir(exist_ok=True)
    ids=keys[selected].T
    report={}
    for s,l in records.items():
        w,cond,actual=(np.concatenate(ar) for ar in zip(*l))
        stats=aggregate(*ids[:2],actual)
        save_npz(out/f'beams-{s}.npz',map_id=ids[0],route=ids[1],frame=ids[2],beam=w,wsr=actual,conditional=cond)
        report[s]=dict(**stats)
        if not screen: report[s]['paired']=paired_maps([stats['map_wsr']],ref['map_wsr'])
    write_json(out/'summary.json',dict(protocol=PROTOCOL_ID,k=K,params=PARAMS,draws=len(u),amplitude=factor,seconds=perf_counter()-start,
        calibration_hash=file_digest(residual_file),frames=len(selected),methods=report,
        starts='Four highest conditional empirical WSR protected beams, MRT, leakage and archived Gaussian WMMSE; this is a seven-start analytic control.'))
    print(tag,{s:row['mean_wsr_bit_s_hz'] for s,row in report.items()},flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fit',action='store_true')
    cli.add_argument('--screen',action='store_true')
    cli.add_argument('--factors',nargs='+',type=float,default=[])
    cli.add_argument('--steps',nargs='+',type=int,default=[0,4,16])
    cli.add_argument('--draws',type=int,default=64)
    cli.add_argument('--k',type=int,choices=(4,8,16,24),default=8)
    cli.add_argument('--transfer',action='store_true',help='Use the K8 train-supervised phase-equivariant residual predictor')
    a=cli.parse_args()
    K=a.k
    if K!=8:
        PARAMS=('multiscale',2.0,1e-5) if K>=16 else ('fb',3,1e-7)
        BASE=ROOT/f'results/optimization-v2/prediction/k{K}-{"-".join(map(str,PARAMS))}-backtest-risk'
        OUT=ROOT/f'results/optimization-v2/empirical-risk-k{K}'
    if a.transfer:
        if K!=8: cli.error('--transfer is fitted only for K=8')
        BASE=ROOT/'results/optimization-v2/prediction/k8-residual-transfer'
        OUT=ROOT/'results/optimization-v2/empirical-risk-transfer-k8'
        with np.load(BASE/'calibration.npz') as c:TRANSFER={key:c[key] for key in ('beta','coef')}
    OUT.mkdir(parents=True,exist_ok=True)
    if a.fit: fit()
    for factor in a.factors: run(factor,sorted(set(a.steps)),a.draws,a.screen)
