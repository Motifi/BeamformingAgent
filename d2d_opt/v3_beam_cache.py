"""Cache a frozen K24 hidden-state readout and its causal native anchor, train/dev only."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from d2d_history.train import batch_data
from .learned_replay import load_run


OUT = ROOT / "results/optimization-v3/beam"
SOURCE = ROOT / "results/optimization-v2/learned/hidden-multiscale-implicit-t1024-k24"


@torch.inference_mode()
def extract(model, mod, history, weight, noise):
    hidden = model.encode(history, weight, noise)
    ctx = hidden[:,1::2].reshape(len(history),8,8,-1)
    numeric = mod.decode(hidden, model.head.final_norm, model.head.features)
    rows = torch.view_as_complex(numeric[...,:-4].reshape(len(ctx),8,8,-1,4,2).contiguous())
    gain = torch.expm1(8*numeric[...,-4:-3])
    # Keep local temporal innovations and every causal forecast, all in noise-normalized units.
    rows = rows[...,20:,:] * gain[...,None,:]
    beam,mu,cov = model.head(hidden,12)
    w = numeric[...,-3].mean(2)*4
    return dict(ctx=ctx.half(), rows=rows, mu=mu, cov=cov, weight=w, anchor=beam / np.sqrt(TX_POWER))


def cache(seed,splits):
    import sys
    start=perf_counter()
    model,train,_,_,metrics=load_run(SOURCE/f"seed-{seed}")
    mod=sys.modules[model.__class__.__module__]
    for split in splits:
        if split not in ("train","dev"):
            raise ValueError("Only registered training and development panels are supported")
        folder=OUT/f"cache-{seed}"/split
        if (folder/"manifest.json").exists():
            continue
        folder.mkdir(parents=True,exist_ok=True)
        routes=load_routes(split)
        keys=[(i,int(f)) for i,r in enumerate(routes) for f in r.frames]
        maps={}
        for first in range(0,len(keys),24):
            select=keys[first:first+24]
            h,w,n,truth=batch_data(routes,select,24)
            values=extract(model,mod,h,w,n)
            values["truth"]=truth*torch.sqrt(TX_POWER/n)[:,None,None,None]
            values["true_weight"]=w
            for name,value in values.items():
                data=value.cpu().numpy()
                if name not in maps:
                    maps[name]=np.lib.format.open_memmap(folder/(name+".npy"), "w+", data.dtype, (len(keys),*data.shape[1:]))
                maps[name][first:first+len(select)]=data
            if first%2400==0: print("cache",seed,split,first,len(keys),round(perf_counter()-start,1),flush=True)
        for a in maps.values():
            a.flush()
        ids=np.asarray([(routes[i].map_id,routes[i].route_id,f) for i,f in keys])
        np.save(folder/"ids.npy",ids)
        write_json(folder/"manifest.json",dict(split=split,seed=seed,rows=len(keys),
                   base_checkpoint_sha256=metrics["checkpoint_sha256"],source_sha256=file_digest(Path(__file__)),
                   arrays={key:dict(shape=list(value.shape),dtype=str(value.dtype)) for key,value in maps.items()},
                   seconds=perf_counter()-start,history=24,anchors="Twelve-step native hidden-only beams, unit power",
                   input="Final context tokens, categorical numeric token readouts, posterior and native anchor derive exclusively from the frozen 128-token LFM output. Truth is a separate training target or development metric."))
        print("cached",seed,split,len(keys),perf_counter()-start,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    p.add_argument("--splits",choices=("train","dev"),nargs="+",default=["dev","train"])
    a=p.parse_args()
    for s in a.seeds: cache(s,a.splits)
