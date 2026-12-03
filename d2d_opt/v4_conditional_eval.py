"""Test common fixed near-optimal beams with posterior risk, then measure true development WSR."""
from .v4_conditional import OUT, V3, ConditionalNull, CROSS, EPS
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate, write_json, save_npz
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_beam_blend import line
from .v3_direction_eval import objective
from .v3_spatial_modes import phase_align

POWER = np.sqrt(TX_POWER)
VARIANTS = {"mean-only":(0.,0.), "empirical":(0.,0.), "derivative-half":(.5,0.),
            "distribution-half":(0.,.5), "both-half":(.5,.5), "both-full":(1.,1.)}
OLD = V3.parent/"optimization-v2/rank-transfer-hidden-multiscale-implicit-t1024-k24"


def candidate_bank(seed, ids):
    folder=V3/f"beam-blend/seed-{seed}"
    beams=[]
    for tag in ("wmmse-endpoint", "model-endpoint", "learned", "learned-polished", "matched-wmmse"):
        with np.load(folder/f"{tag}.npz") as z:
            np.testing.assert_array_equal(ids, np.column_stack([z[k] for k in ("map_id", "route", "frame")]))
            beams.append(z["beam"])
    bank = np.concatenate([line(beams[0],beams[1]),np.stack(beams[2:],axis=1)],axis=1)
    np.testing.assert_allclose((abs(bank)**2).sum(-1),TX_POWER,rtol=1e-5)
    return bank,beams[0]


def scores(worlds, w, candidates):
    return objective(worlds,w)[0].evaluate(candidates/POWER,False)


def run(seed):
    t=perf_counter()
    cal=ConditionalNull()
    with np.load(OLD/f"seed-{seed}/hidden-decoded.npz") as z:
        x,ids,wt=z["history_norm"],z["ids"],z["weights"].astype(float)
    with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(wt,z["weights"])
        scenarios=z["samples"]
    candidates,anchors=candidate_bank(seed,ids)
    routes=load_routes("dev")
    np.testing.assert_array_equal(ids,[(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    actual=np.concatenate([r.h[r.frames] for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    actual_weights=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in routes])
    predictions={m:[] for m in VARIANTS}
    errors={m:[] for m in VARIANTS}
    for start in range(0,len(ids),8):
        sl=slice(start,start+8)
        w=wt[sl];h=x[sl];worlds=scenarios[sl];c=candidates[sl];a=anchors[sl]
        shift,shape,context=cal.adapt(h,worlds,a)
        alternatives={}
        for method,(m,s) in VARIANTS.items():
            sims=worlds.mean(1,keepdims=True) if method=="mean-only" else worlds+m*shift[:,None]+s*shape
            predictions[method].append(scores(sims,w,c))
            alternatives[method]=sims
        # The archived send-frame channel is first used after every score vector above is fixed.
        aligned=phase_align(actual[sl].astype(complex)*np.sqrt(TX_POWER/noise[sl])[:,None,None,None],worlds.mean(1))
        unit=a/POWER
        z=(aligned*unit[:,None]).sum(-1)
        valid=CROSS[None]&(context["depth"]<.05)&(np.linalg.norm(worlds.mean(1),axis=-1)>.02)
        for method,sims in alternatives.items():
            projection=(sims*unit[:,None,None]).sum(-1)
            complex_error=abs(projection.mean(1)-z)/abs(context["unit"]).clip(EPS)
            power_error=abs(np.log1p((abs(projection)**2).mean(1))-np.log1p(abs(z)**2))
            errors[method].append([valid.sum(),complex_error[valid].sum(),power_error[valid].sum()])
    actual_wsr=np.stack([score_physical(actual,candidates[:,j],actual_weights,noise)[1] for j in range(candidates.shape[1])],axis=1)
    for j,name in ((8,"learned-polished"),(9,"matched-wmmse")):
        with np.load(V3/f"beam-blend/seed-{seed}"/f"{name}.npz") as z:
            np.testing.assert_array_equal(actual_wsr[:,j],z["wsr"])
    left,right=np.triu_indices(candidates.shape[1],1)
    gap=actual_wsr[:,left]-actual_wsr[:,right]
    informative=abs(gap)>=.02
    reports={};out=OUT/f"seed-{seed}";out.mkdir(parents=True,exist_ok=True)
    save={"ids":ids,"true_wsr":actual_wsr}
    for method,parts in predictions.items():
        score=np.concatenate(parts)
        decision=score.argmax(1)
        issued=actual_wsr[np.arange(len(ids)),decision]
        sign=np.sign((score[:,left]-score[:,right])*gap)
        metrics=aggregate(ids[:,0],ids[:,1],issued)
        count,cm,pm=np.sum(errors[method],axis=0)
        reports[method]=dict(**metrics,deep_nulls=int(count),normalized_absolute_complex_error=cm/count,
                             log_leakage_mae=pm/count,informative_pairs=int(informative.sum()),
                             pair_accuracy=float((.5+.5*sign[informative]).mean()),
                             oracle_regret=float((actual_wsr.max(1)-issued).mean()),
                             choices=np.bincount(decision,minlength=candidates.shape[1]).tolist())
        save[method+"_scores"]=score;save[method+"_choice"]=decision;save[method+"_wsr"]=issued
    reports["v3-learned"]=aggregate(ids[:,0],ids[:,1],actual_wsr[:,8])
    reports["v3-matched"]=aggregate(ids[:,0],ids[:,1],actual_wsr[:,9])
    reports["oracle"]=aggregate(ids[:,0],ids[:,1],actual_wsr.max(1))
    base=reports["empirical"]["map_wsr"]
    for k in VARIANTS:
        reports[k]["vs_empirical"]=paired_maps([reports[k]["map_wsr"]],base)
    save_npz(out/"fixed-candidates.npz",**save)
    write_json(out/"result.json",dict(seed=seed,frames=len(ids),training_maps=160,batch=8,seconds=perf_counter()-t,
        candidates=10,source_sha256=file_digest(Path(__file__)),fit_sha256=file_digest(OUT/"fit.npz"),results=reports))
    print(seed,[(k,round(v["mean_wsr_bit_s_hz"],6)) for k,v in reports.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    for s in p.parse_args().seeds:run(s)
