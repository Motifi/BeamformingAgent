"""Low-cost train/dev test of paired space-time propagation above the frozen Doppler center."""
import argparse
import json
import math
import os
from time import perf_counter
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[name]="1"
import numpy as np
import torch
from d2d_beamforming.simulation import ROOT,TX_POWER,data_path,file_digest
from d2d_history.baseline import write_json,save_npz,aggregate
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .propagator import predict,synthetic,guarded_phase
from .v3_beam_joint_bank import source
from .v3_direction import features
from .v3_direction_eval import corrected_center
from .v3_doppler import candidates,complex_read
from .v3_doppler_api import DopplerPoint
from .v3_doppler_eval import predict_data
from .v3_spatial_modes import predict_modes,phase_align


OUT=ROOT/"results/optimization-v3/propagator"
CONTROL=ROOT/"results/optimization-v3/doppler/scenario-control/seed-0"
NAMES=("short_paired","short_curvature","long_paired","long_curvature")


def center(hist,noise,dop):
    gain=np.sqrt(TX_POWER/noise)
    physical=hist.astype(complex)/gain[:,None,None,None,None]
    fl,mu,frame,scale,rho,d,meta=features(physical)
    panel=dict(f=fl,d=d.astype(np.complex64),meta=meta.astype(np.float32))
    old,new=corrected_center(panel,dop.net)
    point=(mu+(new-old)*(rho*scale)[...,None]*frame)*gain[:,None,None,None]
    q,rr=predict_data(panel,candidates(fl),dop.net,dop.col,dop.co)
    initial=complex_read(fl[...,192:200])/rr
    dm=(mu+(q/rr-initial)*(rho*scale)[...,None]*frame)*gain[:,None,None,None]
    weak=predict_modes(hist)
    m=.5*phase_align(dm,point)+.25*(point+phase_align(weak,point))
    return m,(rho*scale)*gain[:,None,None],meta[...,2]


def prepare(split):
    folder=OUT/f"{split}.npz"
    if folder.exists():return
    torch.set_num_threads(1)
    start=perf_counter();dop=DopplerPoint(0);torch.set_num_threads(1)
    x,ids,weight,noise=source(0,split)
    rs=load_routes(split)
    labels=np.concatenate([r.h[r.frames] for r in rs])
    keys=np.asarray([(r.map_id,r.route_id,f) for r in rs for f in r.frames]);np.testing.assert_array_equal(ids,keys)
    # Every training map/route contributes 3 frames. Use the complete development panel.
    take=np.arange(len(x)) if split=="dev" else np.flatnonzero((ids[:,2]-ids[:,2].min())%16==0)
    parts=[]
    for first in range(0,len(take),8):
        ix=take[first:first+8]
        h=x[ix];m,s,g=center(h,noise[ix],dop)
        est=predict(h)
        parts.append((m,s,g,est))
        if first%320==0:print("forecast",split,first,len(take),round(perf_counter()-start,1),flush=True)
    m,s,g,est=[np.concatenate(v) for v in zip(*parts)]
    y=labels[take].astype(complex)*np.sqrt(TX_POWER/noise[take])[:,None,None,None]
    save_npz(folder,ids=ids[take],center=m,scale=s,group=g,basis=est,truth=y,noise=noise[take],weights=weight[take])
    write_json(OUT/f"{split}-manifest.json",dict(split=split,frames=len(take),maps=len(np.unique(ids[take,0])),
               seconds=perf_counter()-start,columns=NAMES,synthetic_two_path_max_errors=synthetic(),code=file_digest(Path(__file__).with_name("propagator.py")),
               inputs="Only the complete causal decoded CSI and registered noise/weight enter each estimate. Truth is saved after all forecasts for scoring or train-only regression."))


def reg_data(d):
    mean,sc=d["center"],d["scale"].clip(1e-9)
    u=mean/np.maximum(np.linalg.norm(mean,axis=-1,keepdims=True),1e-15)
    def aligned(z,ref):return z*guarded_phase((z.conj()*ref).sum(-1,keepdims=True))
    def tang(z,ref):return z-(z*ref.conj()).sum(-1,keepdims=True)*ref
    delta=tang(aligned(d["basis"],mean[...,None,:])-mean[...,None,:],u[...,None,:])/sc[...,None,None]
    delta*=np.minimum(1,5/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-9))
    target=tang(aligned(d["truth"],mean)-mean,u)/sc[...,None]
    mag=np.linalg.norm(mean,axis=-1)
    risk=sc/np.maximum(mag,1e-9)
    rough=np.rint(d["group"]*4).astype(int)
    group=(rough+5*np.eye(8,dtype=int)[None])*5+np.searchsorted([.002,.006,.02,.08],risk)
    return delta,target,group


def fit(delta,y,groups,case,mask):
    # Real signed mixing interpolates among gauge-aligned four-port *directions*.
    cols=([0,2] if case=="static" else [0,1,2,3])
    x=delta[mask][...,cols,:];t=y[mask];g=groups[mask]
    robust=1/np.maximum(1,np.linalg.norm(t,axis=-1))
    def ridge(a,v,wt,prior):
        a=(a*wt[...,None,None]**.5).swapaxes(-1,-2).reshape(-1,len(cols));v=(v*wt[...,None]**.5).ravel()
        gram=(a.conj().T@a).real
        reg=.045*np.trace(gram)/len(cols)+4.
        return np.linalg.solve(gram+reg*np.eye(len(cols)),(a.conj().T@v).real+reg*prior)
    common=ridge(x,t,robust,np.zeros(len(cols)))
    coef=np.empty((50,len(cols)))
    for j in range(50):
        use=g==j
        coef[j]=ridge(x[use],t[use],robust[use],common) if use.sum()>20 else common
    return np.array(cols),coef.clip(-1.5,1.5)


def apply(d,x,g,col,co):
    delta=(co[g][...,None]*x[...,col,:]).sum(-2)
    return d["center"]+d["scale"][...,None]*delta


def directional_loss(center,truth):
    a=np.linalg.norm(center,axis=-1);b=np.linalg.norm(truth,axis=-1)
    cos=abs((center.conj()*truth).sum(-1))**2/np.maximum((a*b)**2,1e-30)
    return np.maximum(0,1-cos)


def residual_stats(d,pred):
    y=d["truth"];cs=directional_loss(pred,y);m=~np.eye(8,dtype=bool)
    valid=(np.linalg.norm(y,axis=-1)>1e-8)&m[None]
    g0=y.conj()[..., :,None]*y[...,None,:];g1=pred.conj()[..., :,None]*pred[...,None,:]
    num=(abs(g1-g0)**2).sum((-1,-2));den=(abs(g0)**2).sum((-1,-2))
    return dict(direction_loss=float(cs[valid].mean()),cross_gram_nmse=float(num[valid].sum()/den[valid].sum()))


def analyze():
    OUT.mkdir(parents=True,exist_ok=True);prepare("train");prepare("dev")
    with np.load(OUT/"train.npz") as z:tr={k:z[k] for k in z}
    with np.load(OUT/"dev.npz") as z:de={k:z[k] for k in z}
    a,b,g=reg_data(tr);xd,_,gd=reg_data(de)
    maps=np.unique(tr["ids"][:,0]); kept=np.isin(tr["ids"][:,0],maps[::4])
    fits={};out={};train_scores={}
    for case in ("static","drift"):
        c,co=fit(a,b,g,case,~kept)
        p=apply(tr,a,g,c,co)
        chop=lambda z:{k:v[kept] for k,v in z.items()}
        train_scores[case]=residual_stats(chop(tr),p[kept])
        c,co=fit(a,b,g,case,np.ones(len(a),bool))
        fits[case+"_col"]=c;fits[case+"_coef"]=co
        out[case]=apply(de,xd,gd,c,co)
    chosen=min(train_scores,key=lambda k:train_scores[k]["direction_loss"])
    frozen={k:residual_stats(de,v) for k,v in dict(center=de["center"],**out).items()}
    save_npz(OUT/"fit.npz",**fits)
    save_npz(OUT/"dev-centers.npz",ids=de["ids"],base=de["center"],**out)
    write_json(OUT/"fit.json",dict(selected=chosen,training_map_validation=train_scores,equal_map_development=False,
               dev_link_diagnostics=frozen,fit_paths=NAMES,training_window=24,source_sha256=file_digest(Path(__file__)),
               fold="Sorted every fourth training map used for model choice, then refit on all 160 training maps."))
    print("fitted",chosen,train_scores,frozen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.parse_args();analyze()
