"""Deploy the fitted paired spatial/temporal propagator from history and system noise only."""
import json
import numpy as np
from d2d_beamforming.simulation import TX_POWER
from .propagator import guarded_phase,predict
from .propagator_study import OUT,center
from .v3_doppler_api import DopplerPoint


class Propagator:
    def __init__(self,seed=0):
        self.prior=DopplerPoint(seed)
        self.variant=json.loads((OUT/"fit.json").read_bytes())["selected"]
        with np.load(OUT/"fit.npz") as z:
            self.col=z[self.variant+"_col"];self.coef=z[self.variant+"_coef"]

    def __call__(self,history,noise_w,*,normalized=False,return_reference=False):
        """Return physical row CSI[B,Rx,Tx,port] in the phase convention of the frozen joint posterior.

        History is chronological through f-1. Normalized input equals physical CSI times
        sqrt(0.0001 W / noise_w). All point estimates returned by this method are physical.
        """
        x=np.asarray(history)
        if x.ndim!=5 or x.shape[1:]!=(24,8,8,4) or not np.iscomplexobj(x):raise ValueError("Expected B complete K24 complex windows")
        n=np.broadcast_to(np.asarray(noise_w,float),(len(x),))
        if not np.isfinite(n).all() or np.any(n<=0):raise ValueError("Invalid receiver noise power")
        gain=np.sqrt(TX_POWER/n)
        h=x if normalized else x*gain[:,None,None,None,None]
        base,sc,rough=center(h,n,self.prior)
        modes=predict(h)
        u=base/np.maximum(np.linalg.norm(base,axis=-1,keepdims=True),1e-15)
        aligned=modes*guarded_phase((modes.conj()*base[...,None,:]).sum(-1,keepdims=True))
        delta=aligned-base[...,None,:]
        delta=(delta-(delta*u[...,None,:].conj()).sum(-1,keepdims=True)*u[...,None,:])/sc.clip(1e-9)[...,None,None]
        delta*=np.minimum(1,5/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-9))
        risk=sc.clip(1e-9)/np.maximum(np.linalg.norm(base,axis=-1),1e-9)
        groups=5*(np.rint(4*rough).astype(int)+5*np.eye(8,dtype=int)[None])+np.searchsorted([.002,.006,.02,.08],risk)
        shift=(self.coef[groups][...,None]*delta[...,self.col,:]).sum(-2)*sc[...,None]
        est=(base+shift)/gain[:,None,None,None]
        if return_reference:return est,base/gain[:,None,None,None]
        return est

    def correction(self,history,noise_w,*,normalized=False,center=None,output_normalized=False):
        """Return an additive four-port direction correction in the specified center's gauge.

        With center=None the reference is the original mixed JointDirections/Doppler/spatial
        center. Supply center[B,Rx,Tx,4] to rotate each link into a different gauge and
        remove its component parallel to that center. The supplied center and the returned
        correction are physical unless output_normalized=True. Zero-norm centers get zero
        correction because their direction and phase are unidentified.
        """
        point,reference=self(history,noise_w,normalized=normalized,return_reference=True)
        delta=point-reference
        if output_normalized:
            n=np.broadcast_to(np.asarray(noise_w,float),(len(point),))
            gain=np.sqrt(TX_POWER/n)[:,None,None,None]
            reference=reference*gain
            delta=delta*gain
        if center is None:return delta
        c=np.asarray(center)
        if c.shape!=reference.shape or not np.iscomplexobj(c) or not np.isfinite(c).all():
            raise ValueError("Expected a finite complex center[B,8,8,4]")
        norm=np.linalg.norm(c,axis=-1,keepdims=True)
        u=c/np.maximum(norm,np.finfo(float).tiny)
        overlap=(reference.conj()*c).sum(-1,keepdims=True)
        rotate=np.divide(overlap,abs(overlap),out=np.zeros_like(overlap),where=abs(overlap)>0)
        delta=delta*rotate
        return delta-(delta*u.conj()).sum(-1,keepdims=True)*u
