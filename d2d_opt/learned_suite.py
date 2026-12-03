"""Run a sequence of independent, freshly initialized, equal-budget development arms."""
import argparse

import torch

from d2d_history.data import load_routes
from .learned_train import OUT, run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms",nargs="+",choices=("identity","lora","k16","projection","projection16","plain","k24","implicit",
                                             "transfer","multiscale16","multiscale24","suffix"))
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    settings=p.parse_args()
    torch.set_num_threads(2)
    train,dev=load_routes("train"),load_routes("dev")
    jobs=((seed,arm) for seed in settings.seeds for arm in settings.arms)
    for seed,arm in jobs:
        k=16 if arm in ("k16","projection16","multiscale16") else 24 if arm in ("k24","multiscale24") else 8
        name= f"hidden-length-t{settings.steps}-k{k}" if arm in ("k16","k24") else f"hidden-{arm}-t{settings.steps}"
        args=argparse.Namespace(k=k,risk=True,projection=arm.startswith("projection"),probe_weight=2.,implicit=arm=="implicit",
                                enhanced=arm.startswith("multiscale") or arm=="transfer",
                                context=arm if arm in ("identity","suffix") else "lfm",
                                adapter="lora" if arm=="lora" else "frozen",name=name,
                                seeds=settings.seeds,steps=settings.steps,batch=8,lr=.0003,
                                train_refine=2,eval_refine=12,eval_batch=8,restore=None)
        if (OUT/name/f"seed-{seed}"/"metrics.json").exists():
            continue
        run(args,train,dev,seed)


if __name__=="__main__":
    main()
