"""Independently re-score all paired issue beams and write the three-seed development report."""
import json
from pathlib import Path
import numpy as np
from d2d_beamforming.metrics import score_physical,TX_POWER
from d2d_beamforming.simulation import file_digest,panel
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .propagator_study import OUT,CONTROL


def read(file):
    return json.loads(file.read_bytes())


def combine(new,reference):
    keys=sorted(reference[0])
    control={k:float(np.mean([r[k] for r in reference])) for k in keys}
    by_seed=[paired_maps([x],y) for x,y in zip(new,reference,strict=True)]
    return dict(by_seed=by_seed,paired_seed_mean=paired_maps(new,control))


def run():
    routes=load_routes("dev")
    ids=np.asarray([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    truth=np.concatenate([r.h[r.frames] for r in routes])
    wt=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    reports={};per_seed=[];hashes={};largest_power=0.;largest_replay=0.
    for seed in range(3):
        sd=f"seed-{seed}";folder=OUT if seed==0 else OUT/sd
        wr=read(folder/"dev-wmmse.json");sr=read(folder/"dev-scenarios-corrected.json")
        rr=read(folder/"dev-scenarios-original.json")
        stats={};layers={};archived={}
        def paired(tag,a,b):
            reports.setdefault(tag,([],[]));reports[tag][0].append(a);reports[tag][1].append(b)
        for k,m in wr["results"].items():
            stats[k]=m["score"]["map_wsr"];layers[k]=m["control"]["map_wsr"]
            paired(k,stats[k],layers[k])
        for k,m in sr["rows"].items():
            stats[k]=m["new"]["map_wsr"];layers[k]=rr["rows"][k]["new"]["map_wsr"];archived[k]=m["original"]["map_wsr"]
            paired(k,stats[k],layers[k])
            paired(k+"_vs_registered_archive",stats[k],archived[k])
            paired(k+"_unchanged_replay_minus_archive",layers[k],archived[k])
        paired("causal_vs_wmmse_same_posterior",stats["mixed"],stats["empirical256"])
        paired("old_causal_vs_wmmse_same_posterior",layers["mixed"],layers["empirical256"])
        paired("new_oracle_minus_causal",stats["all-upper"],stats["mixed"])
        paired("old_oracle_minus_causal",layers["all-upper"],layers["mixed"])
        for file in [folder/"dev-wmmse.npz",folder/"dev-scenarios-corrected.npz",folder/"dev-centers.npz",folder/"dev-scenarios-original.npz"]:
            hashes[str(file.relative_to(OUT))]=file_digest(file)
        for file,policies,record in [(folder/"dev-wmmse.npz",list(wr["results"]),stats),
            (folder/"dev-scenarios-corrected.npz",["mixed","empirical","calibrated"],stats),
            (folder/"dev-scenarios-original.npz",["mixed","empirical","calibrated"],layers)]:
            with np.load(file) as z:
                keys=z["ids"] if "ids" in z.files else np.stack([z[j] for j in ("map_id","route","frame")],axis=-1)
                np.testing.assert_array_equal(ids,keys)
                for k in policies:
                    beam=z[k+"_beam"]
                    s=score_physical(truth,beam,wt,noise)[1];err=float(abs(s-z[k+"_wsr"]).max())
                    norm=float(abs((abs(beam)**2).sum(-1)-TX_POWER).max())
                    out=aggregate(ids[:,0],ids[:,1],s)["map_wsr"]
                    np.testing.assert_allclose(list(out.values()),list(record[k].values()),rtol=1e-9)
                    largest_replay=max(largest_replay,err);largest_power=max(largest_power,norm)
        per_seed.append(dict(seed=seed,solve_seconds=wr["seconds"],scenarios_seconds=sr["elapsed_s"],reference_scenarios_seconds=rr["elapsed_s"],
            unchanged_solve_replay_max_wsr_error=wr["no_change_max_replay_wsr_difference"],
            matched_posterior_max_normalized_error=sr["max_sample_replay_error"]))
    stats={k:combine(*v) for k,v in reports.items()}
    if largest_replay>1e-8 or largest_power>1e-10:raise ValueError((largest_replay,largest_power))
    module_files=sorted(Path(__file__).parent.glob("propagator*.py"))
    inputs={f"seed-{s}":read(CONTROL.parent/f"seed-{s}"/"posterior.json")["sha256"] for s in range(3)}
    write_json(OUT/"three-seed.json",dict(protocol=PROTOCOL_ID,frames=624,maps=8,routes=16,seeds=[0,1,2],
        statistics="First route, then map means; average three seed-matched differences within each map; bootstrap whole development maps.",
        costs=per_seed,results=stats,max_independent_wsr_error=largest_replay,max_tx_power_error_w=largest_power,
        fit_sha256=file_digest(OUT/"fit.npz"),artifact_sha256=hashes,
        source_sha256={f.name:file_digest(f) for f in module_files},strong_original_posterior_sha256=inputs,
        development_route_sha256=list(panel("dev").channel_hashes)))
    for k in ["empirical256","mixed","all-upper","shortlist-upper","causal_vs_wmmse_same_posterior"]:
        v=stats[k]["paired_seed_mean"];print(k,v["baseline"],v["model"],v["difference"],v["ci95"],flush=True)


if __name__=="__main__":run()
