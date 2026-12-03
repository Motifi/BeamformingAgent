"""Recheck complete development beams and aggregate matched seeds by whole map."""
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .v3_direction import OUT


def run():
    routes=load_routes("dev")
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    h=np.concatenate([r.h[r.frames] for r in routes])
    w=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    n=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    by={}
    hashes={}
    for seed in range(3):
        folder=OUT/f"seed-{seed}"
        with np.load(folder/"dev-beams.npz") as z,np.load(folder/"strong-control.npz") as c:
            np.testing.assert_array_equal(c["ids"],ids)
            np.testing.assert_array_equal(np.column_stack([z[k] for k in ("map_id","route","frame")]),ids)
            beams={key:z[key] for key in ("control","v2_ranked","new_joint","union_joint","union_combined","new_hindsight","union_hindsight")}
            beams.update({key:c[key] for key in ("gaussian320","empirical16","empirical64","empirical128")})
            for key,beam in beams.items():
                values=score_physical(h,beam,w,n)[1]
                by.setdefault(key,[]).append(aggregate(ids[:,0],ids[:,1],values)["map_wsr"])
        for name in ("net.pt","fit.json","development.json","strong-control.json","candidate-beams.npz"):
            hashes[(folder/name).relative_to(ROOT).as_posix()]=file_digest(folder/name)
    code=[*Path(__file__).parent.glob("v3_direction*.py"),
          *[Path(__file__).with_name(s) for s in ("predict_doppler.py","predict_nonlinear.py","predict_risk.py","portfolio.py","rate_rank.py")]]
    for path in code:hashes[path.relative_to(ROOT).as_posix()]=file_digest(path)
    for f in (OUT/"train-prep.json",OUT/"dev-prep.json",OUT/"train.npz"):
        hashes[f.relative_to(ROOT).as_posix()]=file_digest(f)
    avg=lambda vals:{key:float(np.mean([r[key] for r in vals])) for key in vals[0]}
    refs={k:avg(by[k]) for k in ("control","v2_ranked","empirical128")}
    compare={name:{r:paired_maps(rows,b) for r,b in refs.items()} for name,rows in by.items()}
    write_json(OUT/"paired.json",dict(protocol=PROTOCOL_ID,split="development",frames=len(ids),seeds=[0,1,2],
               by_seed_map=by,paired=compare,source_and_artifact_sha256=hashes))
    print(compare["union_combined"]["empirical128"],flush=True)


if __name__=="__main__":
    run()
