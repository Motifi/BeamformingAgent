"""Audit realized hidden-only scales and clip a trained widened head at the original limit."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import PROTOCOL_ID, load_routes
from .model_range import VARIANT
from .replay import load_checkpoint
from .train import score_dev, write_json


def distribution(values):
    flat = np.concatenate(values).ravel()
    p50,p90,p99 = np.percentile(flat, [50,90,99]).tolist()
    return dict(p50=p50,p90=p90,p99=p99,maximum=float(flat.max()),fraction_above_2=float(np.mean(flat>2)))


def inspect(path, routes):
    model, stored = load_checkpoint(path)
    cross = ~torch.eye(8,dtype=torch.bool,device="cuda")
    scales, ratios, conditioning = [], [], []

    def record(_, args, output):
        diag = output[1]
        s = diag["scales"]
        ratio = s * diag["price"][:,:,None] / diag["lambdas"][:,None,:]
        scales.append(s[:,cross].detach().cpu().numpy())
        ratios.append(ratio[:,cross].detach().cpu().numpy())
        conditioning.append(diag["condition_numbers"].detach().cpu().numpy())

    hook = model.head.register_forward_hook(record)
    try:
        actual = score_dev(model,routes)
    finally:
        hook.remove()
    result = dict(protocol=PROTOCOL_ID,checkpoint_sha256=stored["checkpoint_sha256"],full_wsr=actual["wsr"],
                  map_wsr=actual["map_wsr"],cross_scales=distribution(scales),price_times_scale_over_lambda=distribution(ratios),
                  cholesky_diagonal_condition_estimate=distribution(conditioning))
    if stored.get("head_variant")==VARIANT:
        def clip(_,args,output):
            cap = model.head.scale_max
            s = (cap * output[..., :1].sigmoid()).clamp_max(2.0)
            logit = s.log() - (cap-s).log()
            return torch.cat((logit,output[...,1:]),-1)
        clip_hook = model.head.link_head.register_forward_hook(clip)
        try:
            clipped = score_dev(model,routes)
        finally:
            clip_hook.remove()
        result.update(clipped_wsr=clipped["wsr"],map_clipped_wsr=clipped["map_wsr"])
    write_json(path.parent/"scale-usage.json",result)
    print(path, result["full_wsr"],result.get("clipped_wsr"),result["cross_scales"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints",type=Path,nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(2)
    routes=load_routes("dev")
    for path in args.checkpoints:
        inspect(path,routes)
