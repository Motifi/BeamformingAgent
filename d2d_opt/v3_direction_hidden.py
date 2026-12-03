"""Compare physical CSI and final-LFM-hidden decoded CSI with identical causal beam anchors."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.spatial_diagnostic import errors,reference_beams
from d2d_history.statistics import paired_maps
from .predict_risk import posterior
from .rate_rank import Ranker,projections,rate
from .v3_direction import OUT
from .v3_direction_api import JointDirections
from .v3_direction_eval import OLD,RANKED,SQRT_P,archived,candidate_sets,conditional_and_rank,objective


def run(seed):
    start=perf_counter()
    torch.set_num_threads(2)
    net=JointDirections(seed)
    folder=OUT/f"seed-{seed}"
    hidden_path=RANKED/f"seed-{seed}/hidden-decoded.npz"
    with np.load(hidden_path) as z:
        decoded,decoded_w,ids=(z[k] for k in ("history_norm","weights","ids"))
    base_model=OLD/f"learned/hidden-multiscale-implicit-t1024-k24/seed-{seed}/frames.npz"
    with np.load(base_model) as z:
        np.testing.assert_array_equal(ids,np.column_stack([z[k] for k in ("map_id","route","send_frame")]))
        native=z["beam"]
    prev=archived(RANKED/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz",ids)
    anchors=np.stack([native,prev],axis=1)
    ranker=Ranker(58)
    ranker.load_state_dict(torch.load(OLD/f"rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt",
                                    map_location="cpu",weights_only=True))
    ranker.eval()
    with np.load(OLD/"prediction/k24-multiscale-2.0-1e-05-backtest-risk/calibration.npz") as z:
        cal,mult=z["covariance"],float(z["inflation"])
    ref=reference_beams()
    rows={}
    outgoing={}
    diag={"raw_multiscale":[],"raw_point":[],"hidden_multiscale":[],"hidden_point":[]}
    offset=0
    for route in load_routes("dev"):
        gain=np.sqrt(TX_POWER/route.noise_w)
        for fs in np.array_split(route.frames,6):
            sl=slice(offset,offset+len(fs))
            offset=sl.stop
            truth=route.h[fs]
            true_weights=np.tile(route.weights,(len(fs),1))
            history=batch(route,24,fs)
            frozen=np.stack([ref[route.map_id,route.route_id,f-1] for f in fs])
            for label,x,weights in (("raw",history,true_weights),("hidden",decoded[sl].astype(complex)/gain,decoded_w[sl])):
                mu,err=net.posterior(x)
                base,cov=posterior(x,("multiscale",2.,1e-5),cal)
                m,e=mu*gain,err*gain
                pool,n=candidate_sets(m,e,weights,anchors[sl])
                obj,_,_=objective(m[:,None]+e[:,1::2],weights)
                joint=obj.evaluate(pool/SQRT_P,False)
                _,ranked=conditional_and_rank(x*gain,m,cov*mult*gain**2,pool,weights,ranker)
                combined=(joint+ranked)/2
                idx={"new_joint":joint[:,:n].argmax(1),"combined":combined.argmax(1)}
                true=(rate(projections(truth.astype(complex)/np.sqrt(route.noise_w),pool))*true_weights[:,None]).sum(-1)
                idx["hindsight"]=true.argmax(1)
                for key,i in idx.items():
                    beam=pool[np.arange(len(fs)),i]
                    score=score_physical(truth,beam,true_weights,route.noise_w)[1]
                    rows.setdefault(label+"_"+key,[]).append(score)
                    outgoing.setdefault(label+"_"+key,[]).append(beam)
                for key,value in (("point",mu),("multiscale",base)):
                    diag[label+"_"+key].append((len(fs),errors(value,truth,frozen,route.noise_w)))
    scores={key:aggregate(ids[:,0],ids[:,1],np.concatenate(v)) for key,v in rows.items()}
    contrast={k:paired_maps([scores["hidden_"+k]["map_wsr"]],scores["raw_"+k]["map_wsr"])
              for k in ("new_joint","combined","hindsight")}
    diagnostic={kind:{k:sum(n*row[k] for n,row in vals)/sum(n for n,_ in vals) for k in vals[0][1]} for kind,vals in diag.items()}
    save_npz(folder/"hidden-versus-raw.npz",ids=ids,**{key:np.concatenate(v) for key,v in outgoing.items()})
    write_json(folder/"hidden-versus-raw.json",dict(seed=seed,frames=len(ids),source_decoder_sha256=file_digest(hidden_path),
               scores=scores,paired_hidden_minus_raw=contrast,seconds=perf_counter()-start,
               anchors=["native hidden-only seed-matched K24 WMMSE head","matched-ranked hidden-only K24 model"],
               diagnostics=diagnostic,inputs="Hidden policy consumes only decoded history, decoded weights, registered noise and hidden-only anchors."))
    print(seed,{k:v["mean_wsr_bit_s_hz"] for k,v in scores.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=0)
    run(p.parse_args().seed)
