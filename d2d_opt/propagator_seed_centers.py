"""Export frozen single-fit corrections with each seed's own hidden history and posterior."""
import argparse
import os
from time import perf_counter
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import save_npz,write_json
from .propagator_api import Propagator
from .propagator_study import OUT
from .v3_beam_joint_bank import source


def folder(seed):
    return OUT if seed==0 else OUT/f"seed-{seed}"


def run(seed):
    start=perf_counter();model=Propagator(seed);torch.set_num_threads(1)
    x,ids,_,n=source(seed,"dev");out=folder(seed);out.mkdir(exist_ok=True,parents=True)
    base=[];new=[]
    for i in range(0,len(ids),8):
        sl=slice(i,i+8)
        q,p=model(x[sl],n[sl],normalized=True,return_reference=True)
        gain=np.sqrt(TX_POWER/n[sl])[:,None,None,None]
        new.append(q*gain);base.append(p*gain)
    if len(ids)!=624 or len(np.unique(ids,axis=0))!=624:raise ValueError("Invalid development frame key coverage")
    save_npz(out/"dev-centers.npz",ids=ids,base=np.concatenate(base),**{model.variant:np.concatenate(new)})
    write_json(out/"center-manifest.json",dict(seed=seed,frames=len(ids),seconds=perf_counter()-start,fit_sha256=file_digest(OUT/"fit.npz"),
        method="Seed-matched posterior, last layer and hidden history; shared train-only propagator fit. No future CSI in generation."))
    print("centers",seed,len(ids),round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=[1,2],required=True);run(p.parse_args().seed)
