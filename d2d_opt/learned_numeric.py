"""Verify chronological complex values at the final decoder hidden state over development."""
import argparse
import inspect
from pathlib import Path

import numpy as np
import torch

from d2d_beamforming.simulation import TX_POWER
from d2d_history.data import load_routes
from d2d_history.train import batch_data, write_json
from .learned_replay import load_run


def run(folder):
    model,train,args,cfg,metrics=load_run(folder)
    dev=load_routes("dev")
    k=int(cfg["history"])
    frames=count=violations=0
    largest=err_squared=truth_squared=0.
    with torch.inference_mode():
        for i,r in enumerate(dev):
            for fs in np.array_split(r.frames,5):
                h,w,n,_=batch_data(dev,[(i,f) for f in fs],k)
                features=train.numeric_features(h,w,n,model.forecast) if hasattr(model,"forecast") else train.numeric_features(h,w,n)
                hidden=model.encode(h,w,n)
                decoder_options={"features":features.shape[-1]} if "features" in inspect.signature(train.decode).parameters else {}
                decoded=train.decode(hidden,model.head.final_norm,**decoder_options)
                err=(decoded-features).abs()
                largest=max(largest,float(err.max()))
                violations+=int((err>2/8192).sum())
                frames+=len(fs)
                normalized=torch.view_as_complex(decoded[...,:k*8].reshape(len(h),8,8,k,4,2).contiguous())
                amp=torch.expm1(8*decoded[...,-4:-3])*torch.sqrt(n/TX_POWER)[:,None,None,None]
                reconstruct=(normalized*amp.unsqueeze(-2)).permute(0,3,1,2,4)
                err_squared+=float((reconstruct-h).abs().double().square().sum())
                truth_squared+=float(h.abs().double().square().sum())
                count+=h.numel()
    result=dict(k=k,frames=frames,complex_coefficients=count,feature_max_abs_error=largest,
                feature_coordinates_error_exceeding_two_quanta=violations,
                chronological_physical_csi_relative_l2=(err_squared/truth_squared)**.5,
                checkpoint_sha256=metrics["checkpoint_sha256"])
    write_json(folder/"all-dev-numeric-audit.json",result)
    print(folder,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    for directory in p.parse_args().folders:
        run(directory)
