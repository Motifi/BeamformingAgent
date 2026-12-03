"""Physically rescore the Doppler forecasters and matched 196-beam selection rules."""
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .v3_doppler import OUT,PARENT


def run():
    dev=load_routes("dev")
    ids=np.array([(r.map_id,r.route_id,f) for r in dev for f in r.frames])
    h=np.concatenate([r.h[r.frames] for r in dev])
    w=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in dev])
    n=np.concatenate([np.full(len(r.frames),r.noise_w) for r in dev])
    keys=("gaussian320","empirical0","empirical16","empirical64","empirical128")
    by={}
    costs=[]
    provenance={}
    diagnostic=[]
    def record(key,beam):
        score=score_physical(h,beam,w,n)[1]
        row=aggregate(ids[:,0],ids[:,1],score)["map_wsr"]
        by.setdefault(key,[]).append(row)
    for seed in (0,1,2):
        folder=OUT/f"seed-{seed}"
        config=json.loads((folder/"fit.json").read_bytes())
        name=config["selected"]
        for root,tag in [(folder/f"{name}-wmmse.npz","doppler"),(PARENT/f"seed-{seed}/strong-control.npz","neural")]:
            with np.load(root) as z:
                np.testing.assert_array_equal(z["ids"],ids)
                for key in keys:record(tag+"_"+key,z[key])
        wk=json.loads((folder/f"{name}-wmmse.json").read_bytes())
        old=json.loads((PARENT/f"seed-{seed}/strong-control.json").read_bytes())
        fd=json.loads((folder/"point-diagnostics.json").read_bytes())
        diagnostic.append(fd["projections"])
        row=dict(seed=seed,fitted_variant=name,fitting_seconds=config["seconds"],diagnostic_seconds=fd["seconds"],
                 doppler_solver_seconds=wk["seconds"],neural_solver_seconds=old["seconds"])
        pool=OUT.parent/f"mixed-solver/seed-{seed}/candidates.npz"
        with np.load(pool) as archive,np.load(folder/"mixed196-decisions.npz") as selections:
            np.testing.assert_array_equal(archive["ids"],ids)
            np.testing.assert_array_equal(selections["ids"],ids)
            bank=archive["beam"]
            for key in selections.files:
                if key!="ids":record("mixed196_"+key,bank[np.arange(len(bank)),selections[key]])
        cm=json.loads((folder/"mixed196.json").read_bytes())
        row["fixed_pool_seconds"]=cm["seconds"]
        costs.append(row)
        for f in (folder/"fit.npz",folder/"fit.json",folder/f"{name}-wmmse.npz",pool,folder/"mixed196-decisions.npz"):
            provenance[f.relative_to(ROOT).as_posix()]=file_digest(f)
    avg=lambda rows:{key:float(np.mean([r[key] for r in rows])) for key in rows[0]}
    def diff(a,b):return paired_maps(by[a],avg(by[b]))
    pairs={key:diff("doppler_"+key,"neural_"+key) for key in keys}
    contributions=[("doppler_joint","old_joint"),("doppler_mixed_joint","doppler_joint"),
                   ("doppler_mixed_local_joint","doppler_mixed_joint"),("doppler_mixed_rank","old_mixed_rank"),
                   ("doppler_mixed_local_rank","doppler_mixed_rank"),("doppler_mixed_local_rank","old_mixed_rank"),
                   ("doppler_mixed_local_rank","old_mixed_local_rank"),("half_old_half_local_rank","old_mixed_rank")]
    for a,b in contributions:pairs[f"{a}_minus_{b}"]=diff("mixed196_"+a,"mixed196_"+b)
    one=json.loads((OUT/"seed-0/stationary-wmmse.json").read_bytes())
    s0={k:paired_maps([by["doppler_"+k][0]],one["scores"][k]["score"]["map_wsr"]) for k in keys}
    for f in Path(__file__).parent.glob("v3_doppler*.py"):provenance[f.relative_to(ROOT).as_posix()]=file_digest(f)
    write_json(OUT/"paired.json",dict(protocol=PROTOCOL_ID,development_frames=len(ids),seeds=[0,1,2],
        seed_map_wsr=by,paired_seed_averaged=pairs,complete_vs_stationary_seed0=s0,
        measured_costs=costs,projected_diagnostics_by_seed=diagnostic,source_and_artifact_sha256=provenance))
    print({k:(v["model"],v["difference"],v["ci95"]) for k,v in pairs.items()},flush=True)


if __name__=="__main__":
    run()
