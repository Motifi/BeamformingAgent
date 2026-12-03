"""Paired development report for matched strong-origin training."""
import json
import math
import numpy as np
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam_cache import OUT


def read(p):return json.loads(p.read_bytes())


def pair(rows,refs):
    r={m:np.mean([x[m] for x in refs]) for m in refs[0]}
    return paired_maps(rows,r)


def run():
    rt=load_routes("dev")
    bank=OUT/"joint40/seed-0/dev"
    w=np.load(bank/"anchor.npy")*math.sqrt(TX_POWER);ids=np.load(bank/"ids.npy")
    raw=OUT.parent/"directions/seed-0"
    with np.load(raw/"hidden-versus-raw.npz") as z:
        ref=z["hidden_new_joint"];np.testing.assert_array_equal(ids,z["ids"])
    ws=[];rs=[];i=0
    for r in rt:
        s=slice(i,i+len(r.frames));i=s.stop
        ws.extend(score_physical(r.h[r.frames],w[s],r.weights,r.noise_w)[1])
        rs.extend(score_physical(r.h[r.frames],ref[s],r.weights,r.noise_w)[1])
    ae=abs(np.asarray(ws)-rs)
    agg=lambda y:aggregate(ids[:,0],ids[:,1],np.asarray(y))
    audit=dict(gpu=agg(ws),independent_cpu=agg(rs),frame_mae=float(ae.mean()),frame_max_error=float(ae.max()),
               frame_difference_above_point01=int((ae>.01).sum()),frame_keys=624)
    strongest=read(raw/"strong-control.json")["scores"]["empirical128"]["score"]
    rows={}
    for run in sorted(OUT.glob("matched-*-s*-t*")):
        files=sorted(run.glob("seed-*/summary.json"))
        if not files:continue
        a=[read(x) for x in files];b=[read(x.parent/"controls.json") for x in files]
        baseline=[v["anchor"]["map_wsr"] for v in a]
        model=[v["blend"]["map_wsr"] for v in a]
        fresh=[v["same_head_untrained"]["blend"]["map_wsr"] for v in b]
        frozen=[v["old_anchor_trained_head_frozen"]["blend"]["map_wsr"] for v in b]
        d=dict(seeds=[v["config"]["seed"] for v in a],coverage=[v["config"]["unique_training"] for v in a],
               per_seed_train_seconds=[v["train_seconds"] for v in a],calibrated_vs_anchor=pair(model,baseline),
               calibrated_vs_strong128=paired_maps(model,strongest["map_wsr"]),vs_untrained=pair(model,fresh),
               vs_old_transferred=pair(model,frozen),metrics={k:[v[k]["mean_wsr_bit_s_hz"] for v in a]
                   for k in ("anchor","primary","head","empirical","blend","upper")})
        for k in ("head","empirical","upper","primary"):
            d[k+"_vs_anchor"]=pair([v[k]["map_wsr"] for v in a],baseline)
        if all((p.parent/"leakage.json").exists() for p in files):
            diag=[read(p.parent/"leakage.json")["scores"] for p in files]
            d["fixed_anchor_leakage"]={role:{m:float(np.mean([rr[role][m] for rr in diag])) for m in diag[0][role]} for role in diag[0]}
        if all((p.parent/"expanded400.json").exists() for p in files):
            ex=[read(p.parent/"expanded400.json") for p in files]
            d["expanded_400"]={k:pair([v[k]["map_wsr"] for v in ex],[v["forty_upper" if k.endswith("upper") else "anchor"]["map_wsr"] for v in ex])
                                for k in ("four_hundred_causal","four_hundred_upper","ten_upper_on_chosen_origin")}
        if all((p.parent/"raw-matched.json").exists() for p in files):
            raw=[read(p.parent/"raw-matched.json") for p in files]
            d["shared_hidden_raw_replay"]=paired_maps([v["score"]["map_wsr"] for v in raw],strongest["map_wsr"])
            d["shared_hidden_future_perturbation_exact"]=all(v["batch1_future_perturbation_exact"] for v in raw)
        rows[run.name]=d
        v=d["calibrated_vs_anchor"];c=d["calibrated_vs_strong128"]
        print(run.name,len(a),round(v["model"],6),round(v["difference"],6),v["ci95"],round(c["difference"],6))
    write_json(OUT/"matched-development.json",dict(development_frames=len(ids),cpu_anchor_check=audit,
               strong_same_information_wmmse128=strongest,experiments=rows,selection="Designated selector is the 50/50 blend fixed before this matched-origin run."))


if __name__=="__main__":run()
