"""Hand both posteriors the same four strong starts, 128 WMMSE updates and ten original options."""
from .v4_conditional_eval import (OUT, V3, OLD, POWER, ConditionalNull, aggregate, candidate_bank,
                                  load_routes, objective, score_physical, save_npz, write_json, file_digest)
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def scored(seed,ids,outputs,stopped,solve_seconds):
    routes=load_routes("dev")
    np.testing.assert_array_equal(ids,[(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    true=np.concatenate([r.h[r.frames] for r in routes])
    wt=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    dest=OUT/f"seed-{seed}"
    scores={};artifacts={"ids":ids}
    for method,beam in outputs.items():
        np.testing.assert_allclose((abs(beam)**2).sum(-1),POWER**2,rtol=2e-6,atol=1e-12)
        wsr=score_physical(true,beam,wt,noise)[1]
        artifacts[method+"_beam"]=beam;artifacts[method+"_wsr"]=wsr
        scores[method]=dict(**aggregate(ids[:,0],ids[:,1],wsr),**stopped[method])
    save_npz(dest/"wmmse.npz",**artifacts)
    write_json(dest/"wmmse.json",dict(seed=seed,frames=len(ids),candidates=14,initial_pool=10,
               parallel_starts=4,shrinkage=.5,steps=128,seconds=solve_seconds,scores=scores,
               true_weights="physical receiver weights from registered routes",source_sha256=file_digest(Path(__file__))))
    print("wmmse",seed,[(k,v["mean_wsr_bit_s_hz"]) for k,v in scores.items()],flush=True)


def run(seed,score_only):
    t=perf_counter()
    methods=("empirical","conditional-half")
    if score_only:
        out=OUT/f"seed-{seed}"
        saved=json.loads((out/"wmmse.json").read_bytes())
        with np.load(out/"wmmse.npz") as z:
            ids=z["ids"];outputs={k:z[k+"_beam"] for k in methods}
        stopped={k:{f:v for f,v in saved["scores"][k].items() if f.startswith("conditional_")} for k in methods}
        scored(seed,ids,outputs,stopped,saved["seconds"])
        return
    with np.load(OLD/f"seed-{seed}/hidden-decoded.npz") as z:
        x,ids,wt=z["history_norm"],z["ids"],z["weights"].astype(float)
    with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        worlds=z["samples"]
    bank,anchor=candidate_bank(seed,ids)
    fit=ConditionalNull()
    outputs={key:[] for key in methods}
    stopped={key:[] for key in methods}
    for start in range(0,len(ids),8):
        sl=slice(start,start+8)
        sims=worlds[sl];pool=bank[sl];w=wt[sl]
        delta,shape,_=fit.adapt(x[sl],sims,anchor[sl])
        for method,posterior in zip(methods,(sims,sims+.5*delta[:,None]+.5*shape),strict=True):
            obj=objective(posterior,w)[0]
            fixed=obj.evaluate(pool/POWER,False)
            # Starting beams are the long WMMSE, scenario-model, learned-polished and matched-WMMSE.
            anchor_ids=[1,5,8,9]
            for step, extra, values in obj.trajectories(pool[:,anchor_ids]/POWER,[64,128],all_starts=True):
                if step==64:
                    midway=values.max(1)
            stopped[method].extend((values.max(1)-midway).tolist())
            combined=np.concatenate([pool,extra],axis=1)
            choices=np.concatenate([fixed,values],axis=1).argmax(1)
            outputs[method].append(combined[np.arange(len(pool)),choices])
        if start%160==0:print("v4 fixed starts",seed,start,flush=True)
    finished={k:dict(conditional_64_to_128_gain=float(np.mean(v)),conditional_64_to_128_min=float(np.min(v))) for k,v in stopped.items()}
    scored(seed,ids,{k:np.concatenate(v) for k,v in outputs.items()},finished,perf_counter()-t)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    for seed in args.seeds:run(seed,args.score_only)
