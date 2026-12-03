"""Recover every chronological training snapshot from the frozen K24 final hidden state."""
import argparse
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from d2d_history.train import batch_data
from d2d_beamforming.simulation import TX_POWER,file_digest
from .learned_replay import load_run
from .v3_beam_cache import SOURCE,OUT


@torch.no_grad()
def run(seed):
    import sys
    folder=OUT/"source-history"/f"seed-{seed}"
    if (folder/"train.json").exists():return
    folder.mkdir(parents=True,exist_ok=True)
    tic=perf_counter();model,_,_,_,metrics=load_run(SOURCE/f"seed-{seed}")
    mod=sys.modules[model.__class__.__module__]
    rs=load_routes("train")
    keys=[(i,int(f)) for i,r in enumerate(rs) for f in r.frames]
    dest=np.lib.format.open_memmap(folder/"history.npy","w+","complex64",(len(keys),24,8,8,4))
    max_err=0.;all_weights=[];noise=[]
    for i in range(0,len(keys),24):
        h,w,n,_=batch_data(rs,keys[i:i+24],24)
        z=model.encode(h,w,n); f=mod.decode(z,model.head.final_norm,model.head.features)
        rows=torch.view_as_complex(f[...,:192].reshape(len(h),8,8,24,4,2).contiguous())
        decoded=(rows*torch.expm1(8*f[...,-4:-3]).unsqueeze(-2)).permute(0,3,1,2,4)
        dest[i:i+len(h)]=decoded.cpu().numpy()
        all_weights.append((f[...,-3].mean(2)*4).cpu().numpy());noise.append(n.cpu().numpy())
        actual=h*torch.sqrt(TX_POWER/n)[:,None,None,None,None]
        max_err=max(max_err,float(((decoded-actual).abs()/(1+actual.abs())).max()))
    dest.flush()
    ids=np.asarray([(rs[i].map_id,rs[i].route_id,f) for i,f in keys])
    np.savez(folder/"system.npz",ids=ids,weights=np.concatenate(all_weights),noise=np.concatenate(noise))
    write_json(folder/"train.json",dict(seed=seed,frames=len(keys),seconds=perf_counter()-tic,
               checkpoint=metrics["checkpoint_sha256"],source=file_digest(Path(__file__)),max_abs_error_over_one_plus_magnitude=max_err,
               scope="Complete K24 normalized history and weights recovered from final hidden states. No future CSI exported."))
    print("history",seed,len(keys),max_err,perf_counter()-tic,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);a=p.parse_args()
    for s in a.seeds:run(s)
