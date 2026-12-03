"""Training-map calibrated K24 hypotheses with locally drifting AR and quadratic phase paths."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import write_json
from d2d_history.data import PROTOCOL_ID
from .v3_direction import OUT as PARENT,DirectionNet,EPS,aligned
from .v3_direction_eval import corrected_center


OUT=ROOT/"results/optimization-v3/doppler"
NAMES=("stationary_ar12","drift_ar12","stationary_ar24","drift_ar24","local_drift_ar16",
       "stationary_two_paths","chirp_two_paths","stationary_four_paths","chirp_four_paths",
       "short_stationary_two_paths","short_chirp_two_paths")
STATIC=(0,2,5,7,9)


def complex_read(a):
    a=np.ascontiguousarray(a,dtype=np.float32)
    return a.view(np.complex64).reshape(*a.shape[:-1],a.shape[-1]//2)


def varying_ar(h,width,order,half_life,ridge=.00005,drift_ridge=.001):
    x=h[:,-width:]
    blocks=np.lib.stride_tricks.sliding_window_view(x,order+1,axis=1)
    forward=blocks
    backward=blocks[...,::-1].conj()
    both=np.concatenate([forward,backward],axis=2)
    length=width-order
    tau=(np.arange(length)-length)/width
    weight=2.**(.5*(np.arange(length)-length+1)/half_life)
    design=both[...,:-1]*weight[None,:,None,None]
    response=both[...,-1:]*weight[None,:,None,None]
    stationary=design.reshape(len(h),-1,order)
    slope=(design*tau[None,:,None,None]).reshape(len(h),-1,order)
    y=response.reshape(len(h),-1,1)
    ref=stationary.conj().swapaxes(-1,-2)
    gram=ref@stationary
    power=np.maximum(gram.diagonal(axis1=-1,axis2=-2).real.mean(-1),1e-20)
    c=np.linalg.solve(gram+np.eye(order)*power[:,None,None]*ridge,ref@y)
    last=x[:,-order:].swapaxes(-1,-2)
    static=(last@c)[...,0]
    full=np.concatenate([stationary,slope],-1)
    adj=full.conj().swapaxes(-1,-2)
    penalty=np.diag([ridge]*order+[drift_ridge]*order)
    cv=np.linalg.solve(adj@full+power[:,None,None]*penalty,adj@y)
    varying=(last@cv[:,:order])[...,0]
    return static,varying


def path_forecasts(h,width,accelerations,orders):
    """Shared four-port sparse complex exponential fit with a linear instantaneous frequency."""
    x=h[:,-width:]
    time=np.arange(width)-(width-1)/2
    tf=(width+1)/2
    accel=np.asarray(accelerations)
    residual=x.copy()
    atoms=[]
    next_atoms=[]
    estimates=[]
    nfft=64
    taper=.5+.5*np.hanning(width)
    for p in range(1,max(orders)+1):
        best=np.full(len(h),-np.inf)
        selected_f=np.zeros(len(h))
        selected_a=np.zeros(len(h))
        for a in accel:
            corrected=residual*(np.exp(-.5j*a*time**2)*taper)[None,:,None]
            spec=(abs(np.fft.fft(corrected,n=nfft,axis=1))**2).sum(-1)
            k=spec.argmax(1)
            rows=np.arange(len(h))
            left=spec[rows,(k-1)%nfft]
            mid=spec[rows,k]
            right=spec[rows,(k+1)%nfft]
            den=np.maximum(2*mid-left-right,1e-15)
            shift=np.clip(.5*(right-left)/den,-.5,.5)
            val=mid+.25*(right-left)*shift
            take=val>best
            selected_f=np.where(take,2*np.pi*((k+shift+nfft/2)%nfft-nfft/2)/nfft,selected_f)
            selected_a=np.where(take,a,selected_a)
            best=np.maximum(best,val)
        atom=np.exp(1j*(selected_f[:,None]*time+.5*selected_a[:,None]*time**2))
        atoms.append(atom)
        next_atoms.append(np.exp(1j*(selected_f*tf+.5*selected_a*tf**2)))
        v=np.stack(atoms,-1)
        adj=v.conj().swapaxes(-1,-2)
        amplitudes=np.linalg.solve(adj@v+np.eye(p)*width*1e-4,adj@x)
        residual=x-v@amplitudes
        if p in orders:
            estimates.append((np.stack(next_atoms,-1)[:,None]@amplitudes)[:,0])
    return estimates


def candidates(encoded):
    x=complex_read(encoded[...,:192]).reshape(-1,24,4).astype(np.complex128)
    a12=varying_ar(x,12,4,6.)
    a24=varying_ar(x,24,7,12.)
    a16=varying_ar(x,16,4,3.,drift_ridge=.0003)[1]
    accel=[0.,-.004,.004,-.016,.016,-.048,.048]
    s2,s4=path_forecasts(x,24,[0.],(2,4))
    c2,c4=path_forecasts(x,24,accel,(2,4))
    short=path_forecasts(x,12,[0.],(2,))[0]
    shortc=path_forecasts(x,12,accel,(2,))[0]
    raw=np.stack([*a12,*a24,a16,s2,c2,s4,c4,short,shortc],axis=-2)
    cap=2*np.max(np.linalg.norm(x,axis=-1),axis=1)[:,None,None]
    raw*=np.minimum(1.,cap/np.maximum(np.linalg.norm(raw,axis=-1,keepdims=True),EPS))
    return raw.reshape(*encoded.shape[:3],len(NAMES),4).astype(np.complex64)


def prepare(split):
    start=perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(PARENT/f"{split}.npz") as z:
        f=z["f"]
        ids=z["ids"]
    rows=[]
    for chunk in np.array_split(f,int(np.ceil(len(f)/12))):
        rows.append(candidates(chunk))
        if len(rows)%64==0:print(split,len(rows),flush=True)
    np.savez(OUT/f"{split}-basis.npz",ids=ids,forecast=np.concatenate(rows))
    write_json(OUT/f"{split}-basis.json",dict(protocol=PROTOCOL_ID,frames=len(ids),names=NAMES,
               parent_sha256=file_digest(PARENT/f"{split}.npz"),source_sha256=file_digest(Path(__file__)),
               seconds=perf_counter()-start))


def normalized(data,net,basis):
    base=complex_read(data["f"][...,192:200])
    rho=np.exp(data["meta"][...,1:2])
    _,pred=corrected_center(data,net)
    prior=pred*rho
    target=aligned(base+rho*data["error"],prior)
    direction=prior/np.maximum(np.linalg.norm(prior,axis=-1,keepdims=True),EPS)
    def tangent(x,d):
        return x-d*(x*d.conj()).sum(-1,keepdims=True)
    candidates=aligned(basis,prior[...,None,:])
    dr=tangent((candidates-prior[...,None,:])/rho[...,None],direction[...,None,:])
    dr*=np.minimum(1.,4/np.maximum(np.linalg.norm(dr,axis=-1,keepdims=True),EPS))
    desired=tangent((target-prior)/rho,direction)
    desired*=np.minimum(1.,4/np.maximum(np.linalg.norm(desired,axis=-1,keepdims=True),EPS))
    # Bins condition on predecision risk, four-port coherence and desired/cross role.
    rough=np.rint(4*data["meta"][...,2]).astype(int)
    direct=np.eye(8,dtype=int)[None]
    groups=6*(rough+5*direct)+np.searchsorted([.0015,.003,.007,.018,.065],rho[...,0])
    return dr,desired,groups,prior,rho,target


def fit_weights(v,y,groups,columns,penalty):
    x=v[...,columns,:]
    norm=np.linalg.norm(y,axis=-1)
    wt=1/np.maximum(1.,norm)
    xt=np.ascontiguousarray(x*wt[...,None,None]**.5)
    yt=np.ascontiguousarray(y*wt[...,None]**.5)
    coef=np.zeros((60,len(columns)))
    for i in range(60):
        take=groups==i
        if not np.any(take):continue
        A=xt[take].transpose(0,2,1).reshape(-1,len(columns))
        b=yt[take].ravel()
        gram=(A.conj().T@A).real
        prior=np.eye(len(columns))*(penalty*(200+take.sum()))
        coef[i]=np.linalg.solve(gram+prior,(A.conj().T@b).real)
    return coef


def apply_weights(prior,rho,dr,group,col,coef):
    delta=np.einsum("...k,...kp->...p",coef[group],dr[...,col,:],optimize=True)
    delta*=np.minimum(1.,2./np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),EPS))
    new=prior+delta*rho
    return new*np.linalg.norm(prior,axis=-1,keepdims=True)/np.maximum(np.linalg.norm(new,axis=-1,keepdims=True),EPS)


def load(split):
    with np.load(PARENT/f"{split}.npz") as z:
        data={k:z[k] for k in (("f","d","meta","ids","error") if split=="train" else
                                ("f","d","meta","ids","error","mu","frame","scale","rho"))}
    with np.load(OUT/f"{split}-basis.npz") as z:
        np.testing.assert_array_equal(data["ids"],z["ids"])
        basis=z["forecast"]
    return data,basis


def network(seed):
    folder=PARENT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    net=DirectionNet(cfg["features"])
    net.load_state_dict(torch.load(folder/"net.pt",weights_only=True,map_location="cpu"))
    net.eval()
    return net


def fit(seed):
    start=perf_counter()
    torch.set_num_threads(2)
    data,basis=load("train")
    dr,y,g,prior,rho,target=normalized(data,network(seed),basis)
    # An entire map is either in fit or validation, assigned by sorted training IDs.
    maps=np.unique(data["ids"][:,0])
    valid=np.isin(data["ids"][:,0],maps[::5])
    cross=~np.eye(8,dtype=bool)
    active=(np.linalg.norm(prior,axis=-1)>1e-8)&cross
    choices={}
    coefs={}
    for key,col in (("stationary",STATIC),("drift_ar",(0,1,2,3,4)),("all",tuple(range(len(NAMES))))):
        choices[key]=[]
        for lam in (.001,.01,.05):
            coef=fit_weights(dr[~valid],y[~valid],g[~valid],col,lam)
            estimate=apply_weights(prior[valid],rho[valid],dr[valid],g[valid],col,coef)
            d=estimate/np.maximum(np.linalg.norm(estimate,axis=-1,keepdims=True),EPS)
            true=target[valid]
            orth=true-d*(true*d.conj()).sum(-1,keepdims=True)
            loss=np.arcsinh(np.linalg.norm(orth,axis=-1)/rho[valid,...,0])
            choices[key].append(dict(penalty=lam,validation_loss=float(loss[active[valid]].mean())))
        best=min(choices[key],key=lambda row:row["validation_loss"])
        coefs[key]=fit_weights(dr,y,g,col,best["penalty"])
    folder=OUT/f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    np.savez(folder/"fit.npz",**coefs)
    picked=min(choices,key=lambda name:min(z["validation_loss"] for z in choices[name]))
    write_json(folder/"fit.json",dict(seed=seed,train_frames=len(valid),fit_maps=len(maps)-len(maps[::5]),
               validation_maps=maps[::5].tolist(),criterion="mean asinh normalized prospective cross-link direction error",
               training_search=choices,selected=picked,columns={"stationary":STATIC,"drift_ar":[0,1,2,3,4],"all":list(range(len(NAMES)))},
               seconds=perf_counter()-start,fit_sha256=file_digest(folder/"fit.npz")))
    print(seed,picked,choices,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train-data","dev-data","fit"))
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    if a.action=="fit":fit(a.seed)
    else:prepare(a.action.split("-")[0])
