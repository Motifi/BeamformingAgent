"""Measure endpoint train/dev WSR and Gram errors on the complete registered panels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from d2d_beamforming.simulation import file_digest
from .data import PROTOCOL_ID, load_routes
from .replay import load_checkpoint
from .train import OUT, score_dev, write_json


def summarize():
    """Keep fitted-panel evidence identifiable even when a subset of seeds was probed."""
    groups = {}
    for path in sorted(OUT.glob("*/seed-*/train-dev-generalization.json")):
        item = json.loads(path.read_bytes())
        metrics = json.loads((path.parent/"metrics.json").read_bytes())
        if item["protocol"] != PROTOCOL_ID or item["checkpoint_sha256"] != metrics["checkpoint_sha256"]:
            raise ValueError(f"Training evaluation refers to a different checkpoint in {path.parent}")
        train, dev = item["panels"]["train"], item["panels"]["dev"]
        if train["frames"] != 12480 or dev["frames"] != 624:
            raise ValueError(f"Incomplete panels in {path.parent}")
        np.testing.assert_allclose(dev["wsr"],metrics["wsr"],rtol=1e-6,atol=1e-5)
        row = dict(seed=metrics["seed"],train_wsr=train["wsr"],dev_wsr=dev["wsr"],
                   train_minus_dev=train["wsr"]-dev["wsr"],
                   train_gram_mse=train["cross_unit_gram_mse"],dev_gram_mse=dev["cross_unit_gram_mse"])
        groups.setdefault(path.parent.parent.name,[]).append(row)
    summaries = {}
    for group, rows in groups.items():
        summaries[group] = dict(seeds=rows, complete={r["seed"] for r in rows}=={0,1,2},
                                means={field:float(np.mean([r[field] for r in rows]))
                                       for field in rows[0] if field!="seed"})
    result = dict(protocol=PROTOCOL_ID,train_frames=12480,dev_frames=624,
                  note="Endpoint WSR on the same 160 training maps, averaged over frames, routes, then maps. The development panel comprises 8 different maps.",
                  precision=dict(input="complex64",ar_fit="complex128 when used",tokenizer="float32",
                                 backbone="bfloat16",head="float32/complex64",physical_wsr="complex128/float64"),
                  groups=summaries)
    write_json(OUT.parent/"training-generalization.json",result)
    print({k:(v["means"]["train_wsr"],v["means"]["dev_wsr"]) for k,v in summaries.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--summary",action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize()
        return
    if not args.checkpoints:
        parser.error("Provide one or more checkpoints or --summary")
    torch.set_num_threads(2)
    panels = {split: load_routes(split) for split in ("train", "dev")}
    for path in args.checkpoints:
        model, _ = load_checkpoint(path)
        scores = {split: score_dev(model, routes) for split, routes in panels.items()}
        result = dict(protocol=PROTOCOL_ID, checkpoint_sha256=file_digest(path), panels=scores)
        write_json(path.parent/"train-dev-generalization.json",result)
        print(path, {split: round(row["wsr"],5) for split,row in scores.items()},flush=True)


if __name__=="__main__":
    main()
