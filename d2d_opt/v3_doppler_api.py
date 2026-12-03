"""Frozen Doppler-fusion point forecast for raw or final-hidden decoded K24 histories."""
import json

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import file_digest
from .v3_direction import features
from .v3_doppler import OUT,candidates,complex_read,network
from .v3_doppler_eval import predict_data


class DopplerPoint:
    """Return physical four-port row channels from the observations available at f−1."""

    def __init__(self,seed=0,variant=None):
        folder=OUT/f"seed-{seed}"
        fit=json.loads((folder/"fit.json").read_bytes())
        key=variant or fit["selected"]
        if file_digest(folder/"fit.npz")!=fit["fit_sha256"]:
            raise ValueError("Changed train-calibrated Doppler weights")
        self.col=fit["columns"][key]
        with np.load(folder/"fit.npz") as z:self.co=z[key]
        torch.set_num_threads(2)
        self.net=network(seed)

    def __call__(self,history,*,normalized=False,noise_w=None):
        x=np.asarray(history)
        if normalized:
            if noise_w is None:raise ValueError("Normalized history needs its physical noise")
            noise=np.broadcast_to(np.asarray(noise_w,float),(len(x),))
            if not np.isfinite(noise).all() or (noise<=0).any():raise ValueError("Noise must be positive")
            x=x.astype(np.complex128)*np.sqrt(noise/TX_POWER)[:,None,None,None,None]
        fl,mu,frame,scale,rho,d,meta=features(x)
        data=dict(f=fl,d=d.astype(np.complex64),meta=meta.astype(np.float32))
        pred,saved_rho=predict_data(data,candidates(fl),self.net,self.col,self.co)
        original=complex_read(fl[...,192:200])/saved_rho
        return mu+(pred/saved_rho-original)*(rho*scale)[...,None]*frame
