"""Fixed 196-beam development test of drifting paths, weak spatial modes and local covariance."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .rate_rank import Ranker
from .v3_direction import EPS,aligned,features
from .v3_direction_api import JointDirections
from .v3_direction_eval import canonical_order,corrected_center,objective,OLD,RANKED
from .v3_doppler import OUT,candidates,complex_read,load
from .v3_doppler_api import DopplerPoint
from .v3_doppler_eval import predict_data
from .v3_local_risk import calibrated,historical_errors
from .v3_spatial_eval import candidate_inputs,score_set
from .v3_spatial_modes import predict_modes,phase_align


class MatchedPosteriors:
    """Two fitted train-only posteriors with identical nearest-route innovation indices."""
    def __init__(self,seed):
        self.base=JointDirections(seed)
        self.predictor=DopplerPoint(seed)
        tr,basis=load("train")
        center,rho=predict_data(tr,basis,self.predictor.net,self.predictor.col,self.predictor.co)
        center=center/rho
        y=complex_read(tr["f"][...,192:200])/rho+tr["error"]
        error=aligned(y,center)-center
        error*=np.minimum(1.,12./np.maximum(np.linalg.norm(error,axis=-1,keepdims=True),EPS))
        order,_=canonical_order(tr["meta"])
        self.doppler_bank=np.take_along_axis(error.reshape(-1,64,4),order[...,None],axis=1)

    def read(self,x):
        """Physical chronological histories in, physical channel centers and innovations out."""
        f,original,frame,scale,rho,d,meta=features(x)
        panel=dict(f=f,d=d.astype(np.complex64),meta=meta.astype(np.float32))
        centered,new=corrected_center(panel,self.base.net)
        units=(scale*rho)[...,None]*frame
        neural=original+(new-centered)*units
        improved,saved_rho=predict_data(panel,candidates(f),self.predictor.net,self.predictor.col,self.predictor.co)
        doppler=original+(improved/saved_rho-centered)*units
        order,desc=canonical_order(panel["meta"])
        _,neighbors=self.base.tree.query(np.clip((desc-self.base.loc)/self.base.scale,-5,5),k=640,workers=1)
        selected=[]
        for row in neighbors:
            _,pos=np.unique(self.base.route[row],return_index=True)
            chosen=row[np.sort(pos)[:64]]
            if len(chosen)!=64:raise ValueError("Insufficient independent training routes")
            selected.append(chosen)
        selected=np.stack(selected)
        inv=np.argsort(order,axis=1)[:,None,:,None]
        def get(bank):
            a=np.take_along_axis(bank[selected],inv,axis=2)
            return a.reshape(len(x),64,8,8,4)*units[:,None]
        return neural,get(self.base.bank),doppler,get(self.doppler_bank)


def comparison_sums(samples,weights,beam):
    return objective(samples,weights)[0].evaluate(beam/np.sqrt(TX_POWER),False)


def run(seed):
    t=perf_counter()
    torch.set_num_threads(1)
    folder=OUT/f"seed-{seed}"
    archive=OUT.parent/f"mixed-solver/seed-{seed}/candidates.npz"
    with np.load(archive) as z:
        ids=z["ids"]
        banks=z["beam"]
        old={k:z[k].astype(float) for k in ("empirical","blended","calibrated","mixed_rank")}
    if banks.shape!=(624,196,8,4):raise ValueError("Unexpected fixed development candidate pool")
    handle=MatchedPosteriors(seed)
    source=RANKED/f"seed-{seed}/hidden-decoded.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        hx,weight,cov=z["history_norm"],z["weights"].astype(float),z["cov_norm"].astype(complex)
    rank=Ranker(58).eval()
    rankfile=OLD/f"rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt"
    rank.load_state_dict(torch.load(rankfile,weights_only=True,map_location="cpu"))
    scores_all={}
    physical_wsr={}
    choices={}
    offset=0
    replay=0.
    for r in load_routes("dev"):
        gain=np.sqrt(TX_POWER/r.noise_w)
        for fs in np.array_split(r.frames,6):
            sl=slice(offset,offset+len(fs))
            offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,i) for i in fs])
            x=hx[sl]
            wt=weight[sl]
            beam=banks[sl]
            neural,old_err,doppler,new_err=handle.read(x.astype(np.complex128)/gain)
            neural,old_err,doppler,new_err=[v*gain for v in (neural,old_err,doppler,new_err)]
            space=phase_align(predict_modes(x),doppler)
            space0=phase_align(space,neural)
            nblend=.5*(neural+space0)
            blend=.5*(doppler+space)
            oldscore=comparison_sums(neural[:,None]+old_err[:,1::2],wt,beam)
            replay=max(replay,float(abs(oldscore-old["empirical"][sl]).max()))
            old_local=historical_errors(x,neural)
            local=old_local*np.exp(1j*np.angle((neural.conj()*doppler).sum(-1)))[:,None,...,None]
            e0=calibrated(old_err,old_local)[0]["shape25"][:,1::2]
            e1=calibrated(new_err,local)[0]["shape25"][:,1::2]
            held=new_err[:,1::2]
            score=lambda m,e:comparison_sums(m[:,None]+e,wt,beam)
            p_old=score(neural,e0)
            b_old=score(nblend,e0)
            p_new=score(doppler,held)
            b_new=score(blend,held)
            p_local=score(doppler,e1)
            b_local=score(blend,e1)
            # The Gaussian rate correction for the spatial branch is exactly
            # recoverable from the previous fixed scorer on the same beams.
            g0=2*old["calibrated"][sl]-old["empirical"][sl]
            gs=4*old["mixed_rank"][sl]-old["empirical"][sl]-old["blended"][sl]-g0
            gd=score_set(candidate_inputs(x,beam),doppler,cov[sl],wt,rank)
            mix=.25*(p_new+b_new+gd+gs)
            mix_local=.25*(p_local+b_local+gd+gs)
            old_local_mix=.25*(p_old+b_old+g0+gs)
            table={"old_joint":old["empirical"][sl],"old_mixed_joint":old["blended"][sl],
                   "old_mixed_rank":old["mixed_rank"][sl],"old_mixed_local_rank":old_local_mix,
                   "doppler_joint":p_new,"doppler_mixed_joint":b_new,"doppler_local_joint":p_local,
                   "doppler_mixed_local_joint":b_local,"doppler_mixed_rank":mix,"doppler_mixed_local_rank":mix_local,
                   "half_old_half_local_rank":.5*(old["mixed_rank"][sl]+mix_local)}
            pick={key:score.argmax(1) for key,score in table.items()}
            for key,idx in pick.items():
                scores_all.setdefault(key,[]).append(table[key].astype(np.float32))
                choices.setdefault(key,[]).append(idx)
                real=score_physical(r.h[fs],beam[np.arange(len(fs)),idx],r.weights,r.noise_w)[1]
                physical_wsr.setdefault(key,[]).append(real)
        if offset%156==0:print(seed,offset,flush=True)
    if replay>.003:raise ValueError(f"Baseline hidden posterior failed independent replay: {replay}")
    totals={key:aggregate(ids[:,0],ids[:,1],np.concatenate(s)) for key,s in physical_wsr.items()}
    pairs={key:paired_maps([row["map_wsr"]],totals["old_mixed_rank"]["map_wsr"]) for key,row in totals.items()}
    save_npz(folder/"mixed196-decisions.npz",ids=ids,**{k:np.concatenate(v) for k,v in choices.items()})
    save_npz(folder/"mixed196-scores.npz",ids=ids,**{k:np.concatenate(v) for k,v in scores_all.items()})
    write_json(folder/"mixed196.json",dict(seed=seed,frames=len(ids),candidates=196,primary="doppler_mixed_local_rank",
        input="Frozen 196 physical beams, H and receiver weights decoded from final K24 LFM hidden state; registered noise.",
        mode_blend=.5,local_shrinkage=.25,local_error_frames=8,source_sha256=file_digest(Path(__file__)),
        candidate_file_sha256=file_digest(archive),hidden_file_sha256=file_digest(source),ranker_sha256=file_digest(rankfile),
        maximum_replayed_old_empirical_score_error=replay,seconds=perf_counter()-t,scores=totals,vs_previous=pairs))
    print(seed,{k:round(v["mean_wsr_bit_s_hz"],6) for k,v in totals.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    run(p.parse_args().seed)
