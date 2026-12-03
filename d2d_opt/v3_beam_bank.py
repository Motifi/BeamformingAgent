"""Reconstruct the registered old 84 development proposals for paired candidate-ceiling audits."""
import argparse
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
from time import perf_counter
import json
import numpy as np
import torch
from d2d_beamforming.simulation import ROOT, TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import Ranker,candidates
from .v3_beam_cache import OUT


def run(seed):
    old=ROOT/"results/optimization-v2"
    src=old/"rank-transfer-hidden-multiscale-implicit-t1024-k24"/f"seed-{seed}"
    ranked=src/"n32-s8-multiple-matched"
    with np.load(src/"hidden-decoded.npz") as z:
        x=z["history_norm"]; mu=z["mean_norm"].astype(complex); cov=z["cov_norm"].astype(complex)
        wt=z["weights"].astype(float); ids=z["ids"]
    model=Ranker(58).eval()
    model.load_state_dict(torch.load(old/"rate-rank-latest24/s512-stride4"/f"seed-{seed}"/"ranker.pt",weights_only=True))
    start=perf_counter(); qs=[]; ps=[]; ws=[]; offset=0
    for rt in load_routes("dev"):
        for fs in np.array_split(rt.frames,5):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(rt.map_id,rt.route_id,f) for f in fs])
            w,fe,e=candidates(x[sl],wt[sl],TX_POWER,None,None,False,decoded=(mu[sl],cov[sl]),steps=8,n_draws=32,alternatives=True)
            with torch.inference_mode(): p=model(torch.from_numpy(fe),torch.from_numpy(e)).numpy()
            power=abs(np.einsum("brtp,bhtp->bhrt",rt.h[fs].astype(complex),w))**2
            sig=power.diagonal(axis1=-2,axis2=-1).copy(); i=np.arange(8); power[...,i,i]=0
            qs.append((np.log2(1+sig/(rt.noise_w+power.sum(-1)))*rt.weights).sum(-1))
            ps.append((p*wt[sl,None]).sum(-1));ws.append(w)
    truth=np.concatenate(qs);pred=np.concatenate(ps);beam=np.concatenate(ws)
    pred_score=truth[np.arange(len(ids)),pred.argmax(-1)]
    with np.load(ranked/"ranked.npz") as ref: np.testing.assert_allclose(pred_score,ref["wsr"],rtol=1e-10,atol=1e-10)
    oracle=aggregate(ids[:,0],ids[:,1],truth.max(-1))
    declared=json.loads((ranked/"summary.json").read_bytes())["post_scoring_candidate_upper_bound"]["mean_wsr_bit_s_hz"]
    np.testing.assert_allclose(oracle["mean_wsr_bit_s_hz"],declared,rtol=1e-12)
    dest=OUT/"old84"/f"seed-{seed}";dest.mkdir(parents=True,exist_ok=True)
    save_npz(dest/"frames.npz",ids=ids,beam=beam,causal_predicted_wsr=pred,real_wsr=truth)
    write_json(dest/"summary.json",dict(seed=seed,oracle=oracle,seconds=perf_counter()-start))
    print("reconstructed",seed,beam.shape,oracle["mean_wsr_bit_s_hz"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); args=p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:run(seed)
