"""Train new independent seeds using the exact archived source and core recipe."""
import argparse
from pathlib import Path

import torch

from d2d_history.data import load_routes
from .learned_replay import load_run


def run(folder,seeds):
    archived,trainer,args,config,_=load_run(folder)
    del archived
    torch.cuda.empty_cache()
    train,dev=load_routes("train"),load_routes("dev")
    args.seeds=seeds
    args.restore=None
    for seed in seeds:
        destination=folder.parent/f"seed-{seed}"
        if (destination/"metrics.json").is_file():
            raise ValueError(f"Completed seed already exists at {destination}")
        trainer.run(args,train,dev,seed)
        print("Saved",destination,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.folder,args.seeds)
