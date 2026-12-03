"""Perturb the last causal link and check which first-link representations can see it."""
import argparse
from pathlib import Path

import torch

from d2d_history.data import load_routes
from d2d_history.train import batch_data,write_json
from .learned_replay import load_run


def run(folder):
    model,trainer,args,cfg,_=load_run(folder)
    dev=load_routes("dev")
    h,w,n,_=batch_data(dev,[(0,dev[0].frames[0])],cfg["history"])
    changed=h.clone()
    changed[:,:,7,7]=changed[:,:,7,7].flip((1,))
    results={}
    with torch.inference_mode():
        def make(obs):
            if getattr(model,"forecast",None) is not None:
                f=trainer.numeric_features(obs,w,n,model.forecast)
            else:
                f=trainer.numeric_features(obs,w,n)
            return model.tokenizer(f)
        clean,other=make(h),make(changed)
        for layout in ("interleaved","suffix"):
            def front(tokens):
                if layout=="interleaved":
                    return model.backbone(tokens)
                hidden=model.backbone(torch.cat([tokens[:,::2],tokens[:,1::2]],dim=1))
                return torch.stack((hidden[:,:64],hidden[:,64:]),dim=2).flatten(1,2)
            a,b=front(clean),front(other)
            mean_a,cov_a,_=model.head.posterior(a)
            mean_b,cov_b,_=model.head.posterior(b)
            dm=(mean_a-mean_b).abs().reshape(-1,4)[:-1]
            dc=(cov_a-cov_b).abs().reshape(-1,4,4)[:-1]
            results[layout]=dict(first_query_max_abs_hidden_change=float((a[:,1]-b[:,1]).abs().max()),
                                 first_query_relative_l2=float((a[:,1]-b[:,1]).norm()/a[:,1].norm()),
                                 first_link_mean_max_abs_change=float((mean_a[:,0,0]-mean_b[:,0,0]).abs().max()),
                                 first_link_cov_max_abs_change=float((cov_a[:,0,0]-cov_b[:,0,0]).abs().max()),
                                 other_link_means_changed=int((dm.max(-1).values>0).sum()),
                                 other_link_covs_changed=int((dc.amax((-2,-1))>0).sum()),
                                 other_link_max_abs_mean=float(dm.max()),other_link_max_abs_cov=float(dc.max()))
    write_json(folder/"cross-link-context.json",dict(map=int(dev[0].map_id),route=int(dev[0].route_id),
                    send_frame=int(dev[0].frames[0]),perturbation="reverse order only in Rx7/Tx7 observed history",
                    diagnostic="same frozen weights under two token layouts; no future CSI",layout=results))
    print(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
