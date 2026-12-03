"""Registered round-two ablations and longer-budget confirmation on development maps."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from .data import PROTOCOL_ID, load_routes
from .train import OUT, train_one, write_json


SEEDS = (0,1,2)
LENGTHS = (1,4,8,16)
LENGTH_STEPS = 512
BATCH = 16
LONG_STEPS = 4096
ARMS = (("frozen",0.),("lora",0.),("frozen",8.))


def read_metrics(k, adapter, auxiliary, steps):
    rows = []
    for seed in SEEDS:
        path = OUT/f"k{k:02d}-{adapter}-aux{auxiliary:g}-s{steps}-b{BATCH}"/f"seed-{seed}"/"metrics.json"
        row = json.loads(path.read_bytes())
        if (row["seed"]!=seed or row["model"]!={"k":k,"adapter":adapter,"auxiliary":auxiliary}
                or row["protocol"]!=PROTOCOL_ID or row["step"]!=steps or row["frames"]!=624):
            raise ValueError(f"Metrics do not match registered configuration {path}")
        rows.append(row)
    return rows


def mean_score(k, adapter="frozen", auxiliary=0., steps=LENGTH_STEPS):
    return float(np.mean([r["wsr"] for r in read_metrics(k,adapter,auxiliary,steps)]))


def match_forecast_budgets():
    """Change only encoding for the configuration selected by the forecast screen."""
    selected = json.loads((OUT / "forecast-long-selection.json").read_bytes())
    if selected["protocol"] != PROTOCOL_ID:
        raise ValueError("Matched study uses a different forecast protocol")
    arm = selected["long_arm"]
    k, auxiliary = arm["k"], arm["auxiliary"]
    train, dev = load_routes("train"), load_routes("dev")
    for steps in (LENGTH_STEPS, LONG_STEPS):
        name = f"k{k:02d}-ar-frozen-aux{auxiliary:g}-s{steps}-b{BATCH}"
        for seed in SEEDS:
            args = SimpleNamespace(adapter="frozen", auxiliary=auxiliary, steps=steps, batch=BATCH)
            train_one(args, k, seed, train, dev)
            reference = OUT / name / f"seed-{seed}" / "config.json"
            actual = OUT / name.replace("-ar-", "-") / f"seed-{seed}" / "config.json"
            if reference.exists():
                encoded = json.loads(reference.read_bytes())
                raw = json.loads(actual.read_bytes())
                if raw["schedule_sha256"] != encoded["schedule_sha256"]:
                    raise ValueError(f"Unmatched sampling in {name} seed {seed}")


def run_stage(stage, include24=False):
    if stage == "match-forecast":
        match_forecast_budgets()
        return
    if stage == "wide-controls":
        from .model_range import run

        selection = json.loads((OUT / "forecast-long-selection.json").read_bytes())
        if selection["protocol"] != PROTOCOL_ID or selection["long_arm"]["auxiliary"] != 8.:
            raise ValueError("Expected Gram-supervised forecast arm")
        k = selection["long_arm"]["k"]
        train, dev = load_routes("train"), load_routes("dev")
        for seed in SEEDS:
            run(seed, train, dev, LONG_STEPS, k=1, ar=True)
            run(seed, train, dev, LONG_STEPS, k=k, ar=False)
        return
    lengths_screened = (*LENGTHS,24) if include24 else LENGTHS
    suffix = "-k24" if include24 else ""
    length_scores = {k:mean_score(k) for k in lengths_screened}
    best_long = max(lengths_screened[1:],key=length_scores.get)
    best_k = max(lengths_screened,key=length_scores.get)
    registration = dict(protocol=PROTOCOL_ID, seeds=list(SEEDS), batch=BATCH,
                        screen_steps=LENGTH_STEPS, long_steps=LONG_STEPS,
                        mean_wsr_by_history=length_scores, best_any_k=best_k, best_multi_k=best_long,
                        stage2_arms=[dict(adapter=a,auxiliary=b) for a,b in ARMS],
                        rule="maximize mean of all three fixed seeds on the full dev panel; equal map and within-map route weight")
    write_json(OUT/f"raw-history-selection{suffix}.json",registration)
    print(registration,flush=True)
    if stage=="summarize":
        return
    train,dev=load_routes("train"),load_routes("dev")
    if stage=="ablate":
        for a,b in ARMS[1:]:
            for seed in SEEDS:
                args=SimpleNamespace(adapter=a,auxiliary=b,steps=LENGTH_STEPS,batch=BATCH)
                train_one(args,best_long,seed,train,dev)
        return
    arm_scores = [mean_score(best_long,a,b) for a,b in ARMS]
    adapter,auxiliary = ARMS[int(np.argmax(arm_scores))]
    registration["stage2_wsr"]=arm_scores
    registration["long_training_arm"]=dict(adapter=adapter,auxiliary=auxiliary)
    lengths = (best_long,) if stage=="extend-multi" else (best_long,1)
    registration["long_training_K"]=list(lengths)
    write_json(OUT/f"long-budget-selection{suffix}.json",registration)
    for seed in SEEDS:
        for k in lengths:
            args=SimpleNamespace(adapter=adapter,auxiliary=auxiliary,steps=LONG_STEPS,batch=BATCH)
            train_one(args,k,seed,train,dev)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("summarize","ablate","extend","extend-multi","match-forecast","wide-controls"))
    parser.add_argument("--include24",action="store_true",help="Use only after the K=16 extension gate opens.")
    torch.set_num_threads(2)
    args = parser.parse_args()
    run_stage(args.stage,args.include24)
