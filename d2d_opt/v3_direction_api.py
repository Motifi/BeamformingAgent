"""Reusable train-only K24 posterior and joint beam proposals for external rankers."""
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import file_digest
from .portfolio import conventional
from .v3_direction import DirectionNet,EPS,OUT,aligned,features
from .v3_direction_eval import canonical_order,candidate_sets,corrected_center


class JointDirections:
    """Fit-time artifacts only. Returned channel samples are in physical CSI units."""

    def __init__(self,seed=0):
        folder=OUT/f"seed-{seed}"
        cfg=json.loads((folder/"fit.json").read_bytes())
        if file_digest(folder/"net.pt")!=cfg["net_sha256"]:
            raise ValueError("Changed direction network")
        torch.set_num_threads(2)
        self.net=DirectionNet(cfg["features"])
        self.net.load_state_dict(torch.load(folder/"net.pt",weights_only=True,map_location="cpu"))
        self.net.eval()
        with np.load(OUT/"train.npz") as z:
            train={k:z[k] for k in ("f","d","meta","error","ids")}
        self.ids=train["ids"]
        self.route=np.unique(self.ids[:,:2],axis=0,return_inverse=True)[1].flatten()
        old,new=corrected_center(train,self.net)
        residual=aligned(old+train["error"],new)-new
        residual*=np.minimum(1.,12./np.maximum(np.linalg.norm(residual,axis=-1,keepdims=True),EPS))
        order,desc=canonical_order(train["meta"])
        self.bank=np.take_along_axis(residual.reshape(-1,64,4),order[...,None],axis=1)
        self.loc=desc.mean(0)
        self.scale=desc.std(0).clip(.2,None)
        self.tree=cKDTree(np.clip((desc-self.loc)/self.scale,-5,5))

    def posterior(self,history,*,noise_w=None,normalized=False,exclude_train_map=None):
        """Input [B,24,8,8,4]; output physical (point [B,8,8,4], innovations [B,64,8,8,4]).

        normalized=True accepts CSI in units of H*sqrt(TX_POWER/noise_w), e.g. the
        final hidden-state decoder. System noise must then be supplied in watts.
        For ranker training, exclude_train_map is the training map ID of each
        row. It is used only to remove that map from the training innovation bank.
        """
        x=np.asarray(history)
        if normalized:
            if noise_w is None:raise ValueError("Decoded normalized CSI needs receiver noise")
            n=np.broadcast_to(np.asarray(noise_w,float),(len(x),))
            if not np.isfinite(n).all() or (n<=0).any():raise ValueError("Noise must be positive")
            x=x.astype(np.complex128)*np.sqrt(n/TX_POWER)[:,None,None,None,None]
        f,mu,frame,scale,rho,d,meta=features(x)
        panel=dict(f=f,d=d.astype("complex64"),meta=meta.astype("float32"))
        order,desc=canonical_order(panel["meta"])
        forbidden=None if exclude_train_map is None else np.broadcast_to(exclude_train_map,(len(x),))
        _,indices=self.tree.query(np.clip((desc-self.loc)/self.scale,-5,5),k=640 if forbidden is None else 704,workers=1)
        selected=[]
        for i,row in enumerate(indices):
            if forbidden is not None:row=row[self.ids[row,0]!=forbidden[i]]
            _,pos=np.unique(self.route[row],return_index=True)
            choices=row[np.sort(pos)[:64]]
            if len(choices)!=64:raise ValueError("Insufficient independent training routes")
            selected.append(choices)
        selected=np.stack(selected)
        inverse=np.argsort(order,axis=1)
        raw=np.take_along_axis(self.bank[selected],inverse[:,None,:,None],axis=2)
        old,new=corrected_center(panel,self.net)
        units=(rho*scale)[...,None]*frame
        point=mu+(new-old)*units
        innovations=raw.reshape(len(x),64,8,8,4)*units[:,None]
        return point,innovations

    def candidates(self,history,weights,noise_w,*,anchors=None,normalized=False,exclude_train_map=None):
        """Return physical W[B,C,Tx,port]. The optional anchors are [B,2,8,4].

        To reproduce 76 beams supply original empirical WMMSE and seed-matched
        LFM-ranked beams as anchors in that order. With no anchors return only
        the 40 standalone candidates. weights has shape [B,8] or [8].
        """
        n=np.broadcast_to(np.asarray(noise_w,float),(len(history),))
        weight=np.broadcast_to(np.asarray(weights,float),(len(history),8))
        gain=np.sqrt(TX_POWER/n)
        mu,err=self.posterior(history,noise_w=n,normalized=normalized,exclude_train_map=exclude_train_map)
        m=mu*gain[:,None,None,None]
        e=err*gain[:,None,None,None,None]
        standalone=anchors is None
        if standalone:
            anchors=conventional(m)*np.sqrt(TX_POWER)
        if np.shape(anchors)!=(len(m),2,8,4):raise ValueError("Expected two physical joint beams")
        full,count=candidate_sets(m,e,weight,anchors)
        return full[:,:count] if standalone else full
