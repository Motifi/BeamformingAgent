"""Reconstruct every development decision, WSR and bootstrap directly from the physical candidate archives."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from d2d_history.data import load_routes
from d2d_opt.v4_nulls import codebook

HERE=Path(__file__).resolve().parent
V3=ROOT/"results/optimization-v3"
FULL=ROOT/"results/optimization-v4/nulls/full"
TX=np.arange(8)
P=.0001


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def physical(h,beams,wt,noise):
    # Physical complex row h[R,T,port]; one joint beam per column, no conjugation of transmitted w.
    received=np.einsum("brtp,bctp->bcrt",h.astype(np.complex128),beams.astype(np.complex128),optimize=True)
    power=abs(received)**2
    direct=power[...,TX,TX].copy()
    power[...,TX,TX]=0
    return (np.log2(1+direct/(noise[:,None,None]+power.sum(-1)))*wt[:,None]).sum(-1)


def map_rates(values,ids):
    scores={}
    for map_id in np.unique(ids[:,0]):
        mask=ids[:,0]==map_id
        scores[str(map_id)]=float(np.mean([values[mask&(ids[:,1]==r)].mean() for r in np.unique(ids[mask,1])]))
    return scores


def diagnostic_search(h,book,wt,pool,actual):
    """Independent true-CSI greedy search from two fixed and three best emitted causal starts."""
    tx=np.arange(8)
    power=abs(np.einsum("rtp,ctp->crt",h,book,optimize=True))**2
    init=[0,1,*np.argsort(-actual[:-4],kind="stable")[:3]]
    current=abs(np.einsum("rtp,stp->srt",h,pool[init],optimize=True))**2
    for sweep in range(3):
        for t in (tx if sweep%2==0 else tx[::-1]):
            cross=current.copy();cross[:,tx,tx]=0;cross[:,:,t]=0
            interference=1+cross.sum(-1)
            signal=np.broadcast_to(current[:,tx,tx][:,None],(len(init),len(book),8)).copy()
            options=power[:,:,t]
            signal[:,:,t]=options[:,t]
            incoming=options.copy();incoming[:,t]=0
            values=(np.log2(1+signal/(interference[:,None]+incoming[None]))*wt).sum(-1)
            chosen=values.argmax(1)
            current[:,:,t]=options[chosen]
    direct=current[:,tx,tx].copy();current[:,tx,tx]=0
    return float((np.log2(1+direct/(1+current.sum(-1)))*wt).sum(-1).max())


def summarize(seed,ids,h,wt,noise):
    path=FULL/f"seed-{seed}"
    manifest=json.loads((path/"summary.json").read_bytes())
    with np.load(path/"candidates.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        beams,scores,expected=(z[k] for k in ("beam","score","expected"))
    n,k=beams.shape[:2];pos=np.arange(n)
    actual=np.concatenate([physical(h[i:i+8],beams[i:i+8],wt[i:i+8],noise[i:i+8]) for i in range(0,n,8)])
    book_count=manifest["per_tx"];assert book_count==326 and manifest["explicit"]==k
    outputs={"v3-anchor":np.zeros(n,int),"independent-wmmse":np.ones(n,int),"generated":scores[:,:-4].argmax(1),
             "mixed":scores.argmax(1),"matched-wmmse":expected.argmax(1),"explicit-upper":actual.argmax(1)}
    checked={};rates={m:actual[pos,choice] for m,choice in outputs.items()}
    for m,choice in outputs.items():
        if m=="explicit-upper":continue
        with np.load(path/f"{m}.npz") as z:
            np.testing.assert_array_equal(ids,np.column_stack([z[k] for k in ("map_id","route","frame")]))
            np.testing.assert_array_equal(beams[pos,choice],z["beam"])
            delta=float(abs(rates[m]-z["wsr"]).max())
            assert delta<1e-9
            checked[m]=dict(exact_archived_beams=n,max_wsr_abs_error=delta,sha256=sha(path/f"{m}.npz"))
    with np.load(path/"bounds.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        hindsight=z["hindsight_beam"]
        rates["factorized-hindsight"]=physical(h,hindsight[:,None],wt,noise)[:,0]
        np.testing.assert_allclose(rates["factorized-hindsight"],z["reachable"],rtol=0,atol=1e-9)
        np.testing.assert_allclose(rates["explicit-upper"],z["explicit"],rtol=0,atol=1e-9)
    reused=[]
    for mid,rid in dict.fromkeys(map(tuple,ids[:,:2])):
        sel=(ids[:,0]==mid)&(ids[:,1]==rid)
        w=beams[pos[sel][0],outputs["mixed"][sel][0]]
        reused.extend(physical(h[sel],np.broadcast_to(w,(sum(sel),1,8,4)),wt[sel],noise[sel])[:,0])
    rates["route-first-beam"]=np.array(reused)
    with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"]);scen=z["samples"];decoded_w=z["weights"]
    prop=V3/"propagator";variant=json.loads((prop/"fit.json").read_bytes())["selected"]
    centers=(prop if seed==0 else prop/f"seed-{seed}")/"dev-centers.npz"
    with np.load(centers) as z:
        np.testing.assert_array_equal(ids,z["ids"]);scen+=(z[variant]-z["base"])[:,None]
    search=[];max_member=0.
    # The original route partition has 39 frames and 13 equal 3-frame blocks.
    for start in range(0,n,3):
        ix=slice(start,start+3);book=codebook(scen[ix],decoded_w[ix],beams[ix,:2]/np.sqrt(P))
        err=np.max(abs(book*np.sqrt(P)-hindsight[ix,None]),axis=-1).min(1)
        max_member=max(max_member,float(err.max()))
        for j,b in enumerate(book,start=start):
            search.append(diagnostic_search(h[j].astype(complex)*np.sqrt(P/noise[j]),b,wt[j],
                                             beams[j]/np.sqrt(P),actual[j]))
    search_error=float(np.max(abs(np.array(search)-rates["factorized-hindsight"])))
    max_power=float(np.max(abs((abs(beams)**2).sum(-1)-P)))
    upper_power=float(np.max(abs((abs(hindsight)**2).sum(-1)-P)))
    assert max(max_power,upper_power)<1e-10
    report=dict(seed=seed,frames=n,explicit=k,per_tx=book_count,checked=checked,
                max_power_error_w=max_power,hindsight_max_power_error_w=upper_power,
                max_hindsight_codebook_membership_error=max_member,hindsight_independent_search_max_wsr_error=search_error,
                hindsight_independent_search_mean_wsr=float(np.mean(search)),
                three_source_sha256={f:sha(path/f) for f in ("candidates.npz","bounds.npz","summary.json")})
    maps={k:map_rates(v,ids) for k,v in rates.items()}
    for tag,v in manifest["rows"].items():
        np.testing.assert_allclose([maps[tag][k] for k in v["map_wsr"]],list(v["map_wsr"].values()),rtol=0,atol=1e-9)
    report["map_wsr"]=maps
    print(seed,n,k,search_error,max_member,flush=True)
    return report


def run():
    t=perf_counter();routes=load_routes("dev")
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    assert len(np.unique(ids,axis=0))==len(ids)==624 and len(routes)==16 and len(np.unique(ids[:,0]))==8
    h=np.concatenate([r.h[r.frames] for r in routes])
    wt=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    rows=[summarize(s,ids,h,wt,noise) for s in (0,1,2)]
    keys=sorted(rows[0]["map_wsr"]["mixed"])
    rates={k:np.array([[r["map_wsr"][k][m] for m in keys] for r in rows]) for k in rows[0]["map_wsr"]}
    design=json.loads((ROOT/"protocol/history-study-v1.json").read_bytes())["paired_statistics"]
    rng=np.random.default_rng(design["rng_numpy_pcg64_seed"])
    ix=rng.integers(0,len(keys),(design["replicates"],len(keys)))
    table={k:dict(mean=float(v.mean()),seed_means=v.mean(1).tolist(),map_means=dict(zip(keys,v.mean(0).tolist()))) for k,v in rates.items()}
    tests={}
    for a,b in (("mixed","matched-wmmse"),("mixed","independent-wmmse"),("mixed","v3-anchor"),
                ("mixed","route-first-beam"),("explicit-upper","mixed"),("factorized-hindsight","explicit-upper"),
                ("factorized-hindsight","mixed"),("factorized-hindsight","matched-wmmse")):
        diff=(rates[a]-rates[b]).mean(0);ci=np.percentile(diff[ix].mean(1),[2.5,97.5])
        tests[f"{a}_vs_{b}"]=dict(difference=float(diff.mean()),gain_pct=float(100*diff.mean()/rates[b].mean()),
               ci95=ci.tolist(),positive_maps=int((diff>0).sum()),map_differences=dict(zip(keys,diff.tolist())))
    target=table["matched-wmmse"]["mean"]*1.03
    out=dict(seeds=rows,main=table,paired=tests,registered_relative_target=target,
             shortfall_to_3pct=target-table["mixed"]["mean"],seconds=perf_counter()-t,
             scope="624 development frames only; route, map, and model seeds equally weighted at their respective levels.",
             bootstrap=design,source_sha256=sha(Path(__file__)))
    (HERE/"main-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print({k:v["mean"] for k,v in table.items()},tests["mixed_vs_matched-wmmse"],flush=True)


if __name__=="__main__":
    run()
