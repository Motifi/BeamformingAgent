"""Jointly paired space-time shift operators with a local departure-angle drift correction."""
import numpy as np


def guarded_phase(z):
    return np.divide(z,abs(z),out=np.ones_like(z),where=abs(z)>1e-16)


def paired_modes(x,depth,aperture,threshold,maximum):
    n,k,p=x.shape
    tile=np.lib.stride_tricks.sliding_window_view(x,(depth,aperture),axis=(1,2)).reshape(n,-1,depth*aperture)
    cov=tile.swapaxes(1,2)@tile.conj()
    cov+=cov[:,::-1,::-1].conj()
    vals,u=np.linalg.eigh(cov)
    rank=((vals>np.maximum(vals[:,-1:]*threshold**2,1e-35)).sum(-1)).clip(1,maximum)
    out=np.zeros((n,2,4),complex)
    t=np.arange(1-k,1,dtype=float);port=np.arange(p,dtype=float)-1.5
    T,P=np.meshgrid(t,port,indexing="ij")
    T=T.ravel();P=P.ravel()
    # Curvature parameters have bounded phase excursions across the observation aperture.
    U=T/k;V=P/3
    jac=np.stack([U,V,U**2,U*V],axis=-1)
    next_jac=np.stack([np.full(p,1/k),port/3,np.full(p,1/k**2),port/(3*k)],-1)
    observation_weight=np.exp(.4*U)
    for r in np.unique(rank):
        select=rank==r
        space=u[select,:,-r:].reshape(-1,depth,aperture,r)
        def operator(a,b):
            a=a.reshape(len(a),-1,r);b=b.reshape(len(b),-1,r)
            ah=a.conj().swapaxes(1,2)
            return np.linalg.solve(ah@a+np.eye(r)*1e-7,ah@b)
        temporal=operator(space[:,:-1],space[:,1:])
        spatial=operator(space[:,:,:-1],space[:,:,1:])
        # Common eigenvectors pair the two shifts, including near collisions in either axis alone.
        _,q=np.linalg.eig(temporal+(.37+.59j)*spatial)
        qi=np.linalg.pinv(q,rcond=1e-6)
        omega=np.angle((qi@temporal@q).diagonal(axis1=-2,axis2=-1))
        azimuth=np.angle((qi@spatial@q).diagonal(axis1=-2,axis2=-1))
        phi=T[None,:,None]*omega[:,None]+P[None,:,None]*azimuth[:,None]
        next_phi=omega[:,None]+port[None,:,None]*azimuth[:,None]
        y=x[select].reshape(-1,k*p)
        extra=np.zeros((len(y),r,4),float)
        for j in range(3):
            a=np.exp(1j*(phi+np.einsum("bfj,lj->blf",extra,jac)))
            aw=a*observation_weight[None,:,None]
            ah=aw.conj().swapaxes(1,2)
            g=ah@aw
            amp=np.linalg.solve(g+np.eye(r)*(.0001*k*p),(ah@(y*observation_weight)[...,None]))[...,0]
            if j in (0,2):
                phase=next_phi+np.einsum("bfj,pj->bpf",extra,next_jac)
                out[select,0 if j==0 else 1]=np.einsum("bpf,bf->bp",np.exp(1j*phase),amp)
            if j==2:break
            fitted=a*amp[:,None]
            residual=(y-fitted.sum(-1))*observation_weight
            derivative=(1j*fitted[...,None]*jac[None,:,None,:]).reshape(len(y),k*p,4*r)
            derivative=derivative*observation_weight[None,:,None]
            # Remove free complex gain directions before the Gauss-Newton phase update.
            derivative-=aw@np.linalg.solve(g+np.eye(r)*.0001*k*p,ah@derivative)
            dh=derivative.conj().swapaxes(1,2)
            curvature=(dh@derivative).real
            diag=np.diagonal(curvature,axis1=-2,axis2=-1)
            penalty=.035*diag+(.00012*(abs(y)**2).sum(-1))[:,None]+1e-19
            update=np.linalg.solve(curvature+np.eye(4*r)*penalty[:,None],(dh@residual[...,None]).real)[...,0]
            extra+=.7*update.reshape(len(y),r,4).clip(-.9,.9)
    limit=2*np.linalg.norm(x,axis=-1).max(-1)
    out*=np.minimum(1.,limit[:,None,None]/np.maximum(np.linalg.norm(out,axis=-1,keepdims=True),1e-15))
    return out


def predict(h):
    if h.ndim!=5 or h.shape[1:]!=(24,8,8,4) or not np.iscomplexobj(h):raise ValueError("Expected complete chronological K24 complex CSI")
    s=h.astype(np.complex128).transpose(0,2,3,1,4).reshape(-1,24,4)
    gain=np.linalg.norm(s,axis=-1).max(-1).clip(1e-19)
    z=s/gain[:,None,None]
    pred=[]
    for w,d,a,threshold,r in ((12,4,3,.012,4),(24,6,3,.006,6)):
        pred.append(paired_modes(z[:,-w:],d,a,threshold,r))
    return (np.concatenate(pred,axis=1)*gain[:,None,None]).reshape(len(h),8,8,4,4)


def synthetic():
    t=np.arange(25);p=np.arange(4)
    h=(np.exp(1j*(t[:,None]*.32+p*.8))+.7j*np.exp(1j*(-t[:,None]*.71+p*1.84)))
    y=np.broadcast_to(h[:24,None,None,:],(24,8,8,4))[None]
    pred=predict(y)[0,0,0]
    err=abs(pred-h[-1]).max(-1)
    if max(err)>.002:raise ValueError(f"Failed exact two-ray recovery {err}")
    return err.tolist()
