"""Three-seed, whole-map paired contrasts for the K24 local-risk development study."""
import json

import numpy as np

from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import write_json
from d2d_history.statistics import paired_maps
from .v3_local_risk_eval import DIRECTIONS, OUT, POST


def average_maps(rows):
    if any(set(row) != set(rows[0]) for row in rows):
        raise ValueError("Incomplete map pairing")
    return {key:float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main():
    fits = [json.loads((OUT/f"seed-{s}/summary.json").read_bytes()) for s in range(3)]
    controls = [json.loads((OUT/f"seed-{s}/strong-control.json").read_bytes()) for s in range(3)]
    if any((a["seed"],b["seed"],a["frames"],b["frames"]) != (s,s,624,624)
           for s,(a,b) in enumerate(zip(fits, controls, strict=True))):
        raise ValueError("Expected three complete registered development seed panels")
    tags = list(fits[0]["scores"])
    if any(set(r["scores"]) != set(tags) for r in fits):
        raise ValueError("Methods differ among development seeds")
    maps = {t:[r["scores"][t]["map_wsr"] for r in fits] for t in tags}
    strong = {t:[r["scores"][t]["map_wsr"] for r in controls] for t in controls[0]["scores"]}
    matched = {}
    for tag in tags:
        if tag.startswith("raw_") or tag.startswith("fixed_"): continue
        _,variant = tag.split("_",1)
        ref = "fixed_"+variant if variant.startswith("hindsight") else "raw_"+variant.replace("generated76","fixed")
        matched[tag] = paired_maps(maps[tag], average_maps(maps[ref]))
    control_means = {tag:np.mean(list(average_maps(rows).values())) for tag,rows in strong.items()}
    strongest = max(control_means,key=control_means.get)
    solver = {tag:paired_maps(maps[tag],average_maps(strong[strongest])) for tag in tags if "hindsight" not in tag}
    inputs = [DIRECTIONS/"train.npz", POST, ROOT/"protocol/splits.json", ROOT/"protocol/history-study-v1.json"]
    for s in range(3):
        inputs.extend([DIRECTIONS/f"seed-{s}"/n for n in ("fit.json","net.pt","candidate-beams.npz","dev-candidates.npz")])
    write_json(OUT/"three-seed.json",dict(frames=624,maps=8,seeds=[0,1,2],
               input_sha256={p.relative_to(ROOT).as_posix():file_digest(p) for p in inputs},
               three_seed_wsr={tag:np.mean(list(average_maps(rows).values())) for tag,rows in maps.items()},
               paired_vs_matched=matched, local_control_wsr=control_means, strongest_local_control=strongest,
               paired_vs_local_control=solver,
               generation_at_fixed_local_selector={
                   s:paired_maps(maps[f"shape50_generated76_{s}"],average_maps(maps[f"shape50_fixed_{s}"]))
                   for s in ("joint","combined")},
               cpu_run_wall_seconds=dict(recolor_candidates=[r["seconds"] for r in fits],
                                         strong_control=[r["seconds"] for r in controls])))
    print("Matched 76-beam gain",matched["shape50_generated76_joint"]["difference"],
          "strongest tested same-posterior control",strongest,control_means[strongest], flush=True)


if __name__ == "__main__":
    main()
