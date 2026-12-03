"""Physically rescore extended WMMSE, compare map-wise with the issued 402-beam policy."""
import argparse
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_doppler_long_control import BASE,OUT


def read(f):return json.loads(f.read_bytes())


def run(winners_only):
    routes=load_routes("dev")
    truth=np.concatenate([r.h[r.frames] for r in routes])
    weights=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    modes=("winner",) if winners_only else ("winner","all7")
    prior=("gaussian320","empirical64","empirical128","empirical256")
    by={}
    costs=[]
    changes=[]
    hashes={}
    cond={}
    pipeline={}
    for s in range(3):
        f=OUT/f"seed-{s}"
        b=BASE/f"seed-{s}"
        paths={k:b/f"{k}.npz" for k in prior}
        paths.update({f"{m}{t}":f/f"{m}-{t}.npz" for m in modes for t in (512,1024)})
        paths["scenarios"]=BASE.parents[1]/f"scenarios/seed-{s}/mixed.npz"
        for key,path in paths.items():
            with np.load(path) as z:
                np.testing.assert_array_equal(ids,np.column_stack([z[k] for k in ("map_id","route","frame")]))
                real=score_physical(truth,z["beam"],weights,noise)[1]
                np.testing.assert_allclose(real,z["wsr"],rtol=1e-8,atol=2e-6)
            by.setdefault(key,[]).append(aggregate(ids[:,0],ids[:,1],real)["map_wsr"])
            hashes[path.relative_to(ROOT).as_posix()]=file_digest(path)
        timing={"prior_through_256":read(b/"summary.json")["total_wall_seconds"]}
        for m in modes:
            calc=read(f/f"{m}.json")
            timing[m]=calc["costs"]
            cond.setdefault(m,[]).append(calc["convergence"])
            if m=="all7":
                changes.append({k:calc[k] for k in ("max_projector_error_replay256","changed_start_512","changed_start_1024","replay_worker_seconds")})
                with np.load(f/"all-starts.npz") as state:
                    np.testing.assert_array_equal(state["ids"],ids)
                    for mark in (256,512,1024):
                        if state[f"all_condition{mark}"].shape!=(len(ids),7):raise ValueError("Missing WMMSE trajectory")
        costs.append(timing)
    means={k:{m:float(np.mean([z[m] for z in runs])) for m in runs[0]} for k,runs in by.items()}
    absolute={k:float(np.mean(list(v.values()))) for k,v in means.items()}
    strongest=max((k for k in by if k!="scenarios"),key=absolute.get)
    row={k:paired_maps(by["scenarios"],m) for k,m in means.items() if k!="scenarios"}
    diffs={}
    for m in modes:
        for k,ref in ((f"{m}512","empirical256"),(f"{m}1024",f"{m}512")):
            diffs[k]=paired_maps(by[k],means[ref])
    if not winners_only:
        for k in (512,1024):diffs[f"all7_vs_winner{k}"]=paired_maps(by[f"all7{k}"],means[f"winner{k}"])
    v2=ROOT/"results/optimization-v2"
    v3=ROOT/"results/optimization-v3"
    pipeline["single_preparations"]={
        "direction_train_features":read(v3/"directions/train-prep.json")["seconds"],
        "doppler_train_basis":read(v3/"doppler/train-basis.json")["seconds"],
        "frozen_ranker_labels_train":read(v2/"rate-rank-latest24/train-stride4.json")["seconds"],
        "frozen_ranker_labels_dev":read(v2/"rate-rank-latest24/dev-stride1.json")["seconds"],
        "calibration_training_candidates":read(v3/"joint-calibration/train-s8/summary.json")["elapsed"]}
    def by_seed(path,field):return [read(Path(str(path).format(s)))[field] for s in range(3)]
    for name,path,key in (
        ("lfm_optimizer",v2/"learned/hidden-multiscale-implicit-t1024-k24/seed-{}/metrics.json","train_seconds"),
        ("lfm_training_and_native_dev",v2/"learned/hidden-multiscale-implicit-t1024-k24/seed-{}/metrics.json","total_seconds"),
        ("frozen_rate_ranker_fit",v2/"rate-rank-latest24/s512-stride4/seed-{}/summary.json","seconds"),
        ("old84_development_score",v2/"rank-transfer-hidden-multiscale-implicit-t1024-k24/seed-{}/n32-s8-multiple-matched/summary.json","seconds"),
        ("direction_fit",v3/"directions/seed-{}/fit.json","seconds"),("doppler_fit",v3/"doppler/seed-{}/fit.json","seconds"),
        ("local_rate_fit",v3/"joint-calibration/s8-t512/seed-{}/fit.json","seconds"),
        ("weak_spatial",v3/"spatial-modes/seed-{}/summary.json","seconds"),("mixed196",v3/"mixed-solver/seed-{}/summary.json","seconds"),
        ("coordinate332",v3/"coordinate-field/seed-{}/summary.json","seconds"),("continuous",v3/"continuous/seed-{}/summary.json","seconds"),
        ("scenarios402",v3/"scenarios/seed-{}/summary.json","seconds")):
        pipeline[name]=by_seed(path,key)
    result=dict(split="development",frames=len(ids),seeds=[0,1,2],mode="winner-only" if winners_only else "complete",
        strongest_development=strongest,absolute=absolute,target=absolute[strongest]*1.03,seed_map_scores=by,
        scenarios_vs_each=row,contrasts=diffs,conditional_convergence=cond,start_replay=changes,
        timings=costs,upstream_stage_seconds=pipeline,hashes=hashes)
    scenario_reports=[read(v3/f"scenarios/seed-{s}/summary.json")["rows"] for s in range(3)]
    result["retrospective_candidate_limits"]={k:float(np.mean([r[k]["mean_wsr_bit_s_hz"] for r in scenario_reports]))
                                              for k in ("all-upper","shortlist-upper","scenarios-upper")}
    if all((OUT/f"seed-{s}/direct-audit.json").exists() for s in range(3)):
        result["uninterrupted_replay"]=[read(OUT/f"seed-{s}/direct-audit.json") for s in range(3)]
    tag="winner-paired" if winners_only else "paired"
    write_json(OUT/f"{tag}.json",result)
    if not winners_only:
        for rel in ("d2d_opt/v3_doppler_long_control.py","d2d_opt/v3_doppler_long_report.py","d2d_opt/v3_doppler_long_audit.py"):
            path=OUT/"sources"/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            content=(ROOT/rel).read_bytes()
            if path.exists() and path.read_bytes()!=content:raise FileExistsError(path)
            if not path.exists():path.write_bytes(content)
    print(strongest,absolute[strongest],row[strongest],absolute,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--winner-only",action="store_true")
    run(p.parse_args().winner_only)
