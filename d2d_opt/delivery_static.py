"""Keep the eager LFM2 mask on CUDA Graph capture and compare every CPU-ready beam."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.simulation import file_digest
from d2d_history.data import PROTOCOL_ID,history,load_routes
from d2d_history.replay import load_checkpoint
from d2d_history.train import predict,write_json
from .delivery import CapturedDecoder,MODEL_ROOT,OUT,measure


def capture_eager_mask(model,route):
    """Cache the attention/conv masks for a fixed, unpadded batch-one token sequence."""
    backbone = model.backbone
    slots,masks = [],{}
    handles=[backbone.register_forward_pre_hook(lambda _,xs: slots.append(xs[0].detach().clone()))]
    def record(name):
        def read(_, xs, kwargs):
            masks[name] = kwargs['attention_mask']
        return read
    for kind in set(backbone.model.config.layer_types):
        ix = backbone.model.config.layer_types.index(kind)
        handles.append(backbone.model.layers[ix].register_forward_pre_hook(record(kind),with_kwargs=True))
    try:
        f=route.frames[0]
        predict(model,history(route.h,f,model.config.k),route.weights,route.noise_w)
    finally:
        for h in handles:
            h.remove()
    # Eager LFM2 uses the native causal attention fast path and no convolution padding.
    if set(masks)!={'conv','full_attention'} or any(m is not None for m in masks.values()):
        raise ValueError('Expected fixed unpadded LFM2 masks')
    def freeze(_,xs,kwargs):
        return xs,dict(kwargs,attention_mask=masks)
    mask_handle = backbone.model.register_forward_pre_hook(freeze,with_kwargs=True)
    try:
        with torch.inference_mode():
            model.backbone=CapturedDecoder(backbone,slots[0])
    finally:
        mask_handle.remove()


def run(seed,limit):
    routes = load_routes('dev')
    model,stored = load_checkpoint(MODEL_ROOT/f'seed-{seed}'/'checkpoint.pt')
    start=perf_counter()
    capture_eager_mask(model,routes[0])
    torch.cuda.synchronize()
    setup=perf_counter()-start
    result,w,keys,ms=measure(model,routes,limit)
    with np.load(OUT/'full'/f'seed-{seed}'/'frames.npz') as data:
        np.testing.assert_array_equal(keys,data['keys'][:len(w)])
        diff=abs(w-data['eager'][:len(w)])
    location=OUT/('static-probe' if limit else 'static-full')/f'seed-{seed}'
    location.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(location/'frames.npz',keys=keys,graph=w,graph_ms=ms)
    row=dict(protocol=PROTOCOL_ID,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        seed=seed,checkpoint_sha256=stored['checkpoint_sha256'],source_sha256=file_digest(Path(__file__)),
        scope='CPU K8 window packing through CPU physical beam ready',setup_seconds=setup,
        exact_beam_frames=int((diff.max(axis=(-1,-2))==0).sum()),max_abs_beam_diff=float(diff.max()),**result)
    write_json(location/'summary.json',row)
    print(row,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(seed,args.limit)
