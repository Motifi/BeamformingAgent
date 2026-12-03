"""Inference from raw or hidden-decoded 24-frame CSI and registered receiver noise."""
import json
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER
from .propagator_api import Propagator
from .v4_motion import MotionNet,change_center,describe
from .v4_motion_study import OUT,correction


class ReceiverMotion:
    def __init__(self,seed=0,*,mode='shared'):
        if mode not in ('shared','local','shuffled'):raise ValueError('Unknown training context')
        self.seed,self.mode=seed,mode;self.prior=Propagator(seed)
        folder=OUT/f'seed-{seed}';state=torch.load(folder/f'{mode}.pt',map_location='cpu',weights_only=True)
        with np.load(folder/'normalization.npz') as z:self.loc,self.scale=z['loc'],z['scale']
        self.shrink=json.loads((folder/'fit.json').read_bytes())['models'][mode]['shrink']
        self.model=MotionNet(len(self.loc),0,state['layers.5.weight'].shape[0]//2)
        self.model.load_state_dict(state);self.model.eval()

    def correct(self,history,prior_normalized,*,context=None):
        """Both inputs are in the registered noise-normalized units; use the supplied causal center."""
        local,ctx,basis,step,_=describe(history,prior_normalized)
        d=dict(local=local,context=ctx,basis=basis)
        view=self.mode if context is None else context
        if view not in ('shared','local','shuffled'):raise ValueError('Unknown inference context')
        delta=correction(d,self.model,view,self.loc,self.scale)
        return change_center(prior_normalized,step,self.shrink*delta)

    def __call__(self,history,noise_w,*,normalized=False,context=None):
        """Return physical H[f] row estimate [B,Rx,Tx,port] from H[f-24:f] only."""
        x=np.asarray(history);noise=np.broadcast_to(np.asarray(noise_w,float),(len(x),))
        if not np.isfinite(noise).all() or not (noise>0).all():raise ValueError('Nonpositive noise')
        g=np.sqrt(TX_POWER/noise);h=x if normalized else x*g[:,None,None,None,None]
        q=self.prior(h,noise,normalized=True)*g[:,None,None,None]
        return self.correct(h,q,context=context)/g[:,None,None,None]
