"""Summarize raw per-seed scores and paired development-only comparisons."""
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.simulation import ROOT
from d2d_history.baseline import write_json
from d2d_history.data import PROTOCOL_ID
from d2d_history.statistics import paired_maps

OUT=ROOT/"results/optimization-v2/learned"


def mean_map(metrics,key="map_wsr"):
    names=metrics[0][key].keys()
    return {m:float(np.mean([entry[key][m] for entry in metrics])) for m in names}


def run():
    models={}
    history={}
    for p in sorted(OUT.glob("*/seed-*/metrics.json")):
        rec=json.loads(p.read_bytes())
        models.setdefault(p.parent.parent.name,{})[rec["seed"]]=rec
        history[p.parent.parent.name]=json.loads((p.parent/"config.json").read_bytes())["history"]
    controls={1:json.loads((ROOT/"results/history-v1/baseline/k1/summary.json").read_bytes())["map_wsr"]}
    empirical=[]
    for p in OUT.parent.glob("empirical-risk*/dev*-steps64/summary.json"):
        entry=json.loads(p.read_bytes())
        if "k" not in entry and p.parent.parent.name=="empirical-risk":
            entry["k"]=8
        empirical.append(entry)
    for k in (4,8,16,24):
        records=[r for r in empirical if r["k"]==k and r["frames"]==624]
        if records:
            control=max((r["methods"]["64"] for r in records),key=lambda r:r["mean_wsr_bit_s_hz"])
            controls[k]=control["map_wsr"]
    scores={}
    for arm,seeds in models.items():
        entries=list(seeds.values())
        maps=mean_map(entries)
        first=mean_map(entries,"map_first_wsr")
        scores[arm]=dict(seeds=list(seeds),by_seed={sid:r["wsr"] for sid,r in seeds.items()},
                         mean_wsr=float(np.mean(list(maps.values()))),map_wsr=maps,
                         mean_first_wsr=float(np.mean(list(first.values()))),
                         mean_training_seconds=float(np.mean([r["train_seconds"] for r in entries])),
                         update_minus_first=paired_maps([r["map_wsr"] for r in entries],first))
        if history[arm] in controls:
            scores[arm]["same_history_wmmse"]=paired_maps([r["map_wsr"] for r in entries],controls[history[arm]])
    pairs={}
    def paired(left,right):
        if left not in models or right not in models:
            return
        ids=sorted(set(models[left])&set(models[right]))
        a=[models[left][i] for i in ids]
        b=[models[right][i] for i in ids]
        pairs[f"{left} minus {right}"]=dict(seeds=ids,by_seed={i:models[left][i]["wsr"]-models[right][i]["wsr"] for i in ids},
                                             **paired_maps([x["map_wsr"] for x in a],mean_map(b)))
    main="hidden-fb-risk-t512"
    for ctrl in ("hidden-length-t512-k1","hidden-length-t512-k4","hidden-identity-t512","hidden-plain-t0","hidden-identity-t0"):
        paired(main,ctrl)
    for other in ("hidden-length-t512-k16","hidden-lora-t512","hidden-projection-t512","hidden-transfer-t512","hidden-implicit-t512","hidden-suffix-t512"):
        paired(other,main)
    paired("hidden-length-t512-k24","hidden-length-t512-k16")
    paired("hidden-multiscale16-t512","hidden-length-t512-k16")
    paired("hidden-multiscale24-t512","hidden-length-t512-k24")
    paired("hidden-plain-t0","hidden-identity-t0")
    paired("hidden-enhanced-implicit-t1560-k8","hidden-transfer-t512")
    paired("hidden-enhanced-implicit-t1560-k24","hidden-multiscale24-t512")
    paired("hidden-multiscale-implicit-t1024-k24","hidden-multiscale-implicit-identity-t1024-k24")
    for samples in (8,16):
        paired(f"hidden-sampled{samples}-implicit-t1024-k24","hidden-multiscale-implicit-t1024-k24")
        arm=f"hidden-sampled{samples}-implicit-t512-k24"
        reference="hidden-multiscale-implicit-t1024-k24"
        if arm in models and reference in models:
            shared=sorted(set(models[arm])&set(models[reference]))
            checkpoints=[]
            for s in shared:
                curve=json.loads((OUT/reference/f"seed-{s}"/"development-curve.json").read_bytes())
                checkpoints.append(next(row for row in curve if row["step"]==512))
            pairs[arm+" minus same-budget moment"]=dict(seeds=shared,
                    **paired_maps([models[arm][s]["map_wsr"] for s in shared],mean_map(checkpoints)))
    learning={}
    for arm in models:
        curves={}
        for sid in models[arm]:
            path=OUT/arm/f"seed-{sid}"/"development-curve.json"
            if path.exists():
                curves[sid]={mark["step"]:mark for mark in json.loads(path.read_bytes())}
        if not curves:
            continue
        common=sorted(set.intersection(*(set(curve) for curve in curves.values())))
        means={}
        for step in common:
            values=[curve[step] for curve in curves.values()]
            means[step]=dict(steps=step,train_draws=values[0]["draws"],
                             seed_values={sid:curve[step]["wsr"] for sid,curve in curves.items()},
                             map_wsr=mean_map(values),wsr=float(np.mean([r["wsr"] for r in values])))
        delta={}
        for old,new in zip(common,common[1:]):
            delta[f"{new}-{old}"]=paired_maps([curve[new]["map_wsr"] for curve in curves.values()],
                                              means[old]["map_wsr"])
        learning[arm]=dict(seeds=list(curves),marks=means,step_difference=delta)
    write_json(OUT/"development.json",dict(protocol=PROTOCOL_ID,frames=624,maps=8,score=scores,paired=pairs,
                                          learning_curves=learning))
    for k,d in pairs.items():
        print(k,d["seeds"],round(d["difference"],4),[round(c,4) for c in d["ci95"]],flush=True)


if __name__=="__main__":
    run()
