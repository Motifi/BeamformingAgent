"""Change only the proposal center of the frozen 402-beam development scenario policy."""
import argparse
import json
import os
from time import perf_counter
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
import numpy as np
import torch
from d2d_beamforming.metrics import score_physical,TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .propagator_study import OUT,CONTROL
from .v3_scenarios import (BASE,CAL,MODEL,Ranker,CalibratedRate,JointDirections,DopplerPoint,
    phase_align,predict_modes,scenarios,objective,candidate_inputs,score_set,evaluate_bank,projections,rate)


def run(reference,seed,audit=False):
    if audit and not reference:raise ValueError("A sparse original replay requires --reference")
    start=perf_counter()
    seed_dir=f"seed-{seed}"
    folder=OUT if seed==0 else OUT/seed_dir
    original_dir=OUT.parent/"scenarios"/seed_dir
    with np.load(BASE/f"rank-transfer-{MODEL}/{seed_dir}/hidden-decoded.npz") as z:
        xall,wtall,ids=[z[k] for k in ("history_norm","weights","ids")]
    with np.load(OUT.parent/"mixed-solver"/seed_dir/"candidates.npz") as z:
        old=z["beam"];np.testing.assert_array_equal(z["ids"],ids)
    anchors=[]
    for src in (f"coordinate-field/{seed_dir}/expanded-0.5.npz",f"continuous/{seed_dir}/mixed.npz"):
        with np.load(OUT.parent/src) as z:
            anchors.append(z["beam"])
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],axis=-1))
    anchors=np.stack(anchors,axis=1)
    variant=json.loads((OUT/"fit.json").read_bytes())["selected"]
    with np.load(folder/"dev-centers.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        shift=z[variant]-z["base"]
    with np.load(CONTROL.parent/seed_dir/"posterior.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"]);original_samples=z["samples"]
    joint=JointDirections(seed);doppler=DopplerPoint(seed)
    ck=torch.load(CAL/"s8-t512"/seed_dir/"model.pt",weights_only=True,map_location="cpu")
    field=CalibratedRate(ck["channels"]).eval();field.load_state_dict(ck["parameters"])
    ranker=Ranker(58).eval()
    ranker.load_state_dict(torch.load(BASE/"rate-rank-latest24/s512-stride4"/seed_dir/"ranker.pt",weights_only=True,map_location="cpu"))
    torch.set_num_threads(1)
    pos=0;amps=np.sqrt(TX_POWER);all_ws={};issued={};rows=[];sample_error=0.
    keep_index=[]
    for route_index,r in enumerate(load_routes("dev")):
        for block,fs in enumerate(np.array_split(r.frames,10)):
            sl=slice(pos,pos+len(fs));pos=sl.stop
            if audit and block!=route_index%10:continue
            keep_index.extend(range(sl.start,sl.stop))
            keys=np.asarray([(r.map_id,r.route_id,f) for f in fs]);np.testing.assert_array_equal(keys,ids[sl])
            x=xall[sl];wt=wtall[sl].astype(float);gain=amps/np.sqrt(r.noise_w)
            point,error=joint.posterior(x,noise_w=r.noise_w,normalized=True)
            point*=gain;error*=gain
            dop=phase_align(doppler(x,noise_w=r.noise_w,normalized=True)*gain,point)
            spatial=phase_align(predict_modes(x),point)
            base=.5*dop+.25*(point+spatial)
            # Keep the 64 archived additive analogues and their order exactly fixed.
            local=original_samples[sl]-base[:,None]
            mid=base if reference else base+shift[sl]
            expected=original_samples[sl] if reference else original_samples[sl]+shift[sl,None]
            sample_error=max(sample_error,float(abs(expected-(mid[:,None]+local)).max()))
            new=scenarios([mid,dop,spatial],local,wt,anchors[sl])
            bank=np.concatenate([anchors[sl],old[sl],new],axis=1)
            opt,_,cov=objective(mid[:,None]+local[:,1::2],wt)
            alt=objective(point[:,None]+error[:,1::2],wt)[0]
            raw=opt.evaluate(bank/amps,False);ref=alt.evaluate(bank/amps,False)
            ix=np.arange(len(x))[:,None]
            first=np.argsort(-(.75*raw+.25*ref),axis=1,kind="stable")[:,:12]
            polish=next(opt.trajectories(bank[ix,first]/amps,[32],all_starts=True))[1]
            keep=np.concatenate([np.tile(np.arange(2),(len(x),1)),np.argsort(-raw,axis=1)[:,:20],
                                 np.argsort(-ref,axis=1)[:,:20]],axis=1)
            pool=np.concatenate([bank[ix,keep],polish],axis=1)
            full=np.concatenate([bank,polish],axis=1)
            if full.shape[1]!=402 or pool.shape[1]!=54:raise ValueError("Scenario bank changed")
            empirical=opt.evaluate(pool/amps,False);ordinary=alt.evaluate(pool/amps,False)
            rank=score_set(candidate_inputs(x,pool),mid,cov,wt,ranker)
            cal=evaluate_bank(field,x,mid,local,wt,pool)
            scores={"mixed":(empirical+ordinary+rank+cal)*.25,"empirical":empirical,"calibrated":(empirical+cal)*.5}
            # The issued beams are selected before the first access to H[f].
            choices={k:pool[np.arange(len(x)),v.argmax(1)] for k,v in scores.items()}
            truth=r.h[fs]
            for k,w in choices.items():
                vals=score_physical(truth,w,r.weights,r.noise_w)[1]
                all_ws.setdefault(k,[]).append(vals);issued.setdefault(k,[]).append(w)
            for k,w in (("all-upper",full),("shortlist-upper",pool),("scenarios-upper",new)):
                vals=(rate(projections(truth.astype(complex),w)/r.noise_w)*r.weights).sum(-1)
                all_ws.setdefault(k,[]).append(vals.max(1))
            rows.extend(keys)
        print("propagator scenario",pos,624,round(perf_counter()-start,1),flush=True)
    np.testing.assert_array_equal(ids[keep_index],rows)
    if audit:
        checks={}
        for k,parts in issued.items():
            with np.load(original_dir/(k+".npz")) as z:
                src=z["beam"][keep_index];old=z["wsr"][keep_index]
            beam=np.concatenate(parts);ws=np.concatenate(all_ws[k])
            dot=(beam.conj()*src).sum(-1,keepdims=True)
            align=beam*np.divide(dot,abs(dot),where=abs(dot)>0,out=np.ones_like(dot))
            checks[k]=dict(max_wsr_difference=float(abs(ws-old).max()),mean_wsr_difference=float((ws-old).mean()),
                max_aligned_beam_discrepancy=float(abs(align-src).max()),frames_over_1e_minus_5=int((abs(ws-old)>1e-5).sum()))
        write_json(folder/"original-replay.json",dict(seed=seed,number=len(rows),keys=np.asarray(rows).tolist(),checks=checks,
            scope="One of ten original blocks per route, patterned by route index, identical scoring/solving code and restored archived innovations."))
        print("original replay",seed,len(rows),checks,flush=True)
        return
    archived=json.loads((original_dir/"summary.json").read_bytes())["rows"]
    totals={};arrays=dict(ids=ids);power=0.
    for k,ws0 in all_ws.items():
        ws=np.concatenate(ws0);arr=aggregate(ids[:,0],ids[:,1],ws);arrays[k+"_wsr"]=ws
        totals[k]={"new":arr,"original":archived[k],"paired":paired_maps([arr["map_wsr"]],archived[k]["map_wsr"])}
        if k in issued:
            w=np.concatenate(issued[k]);arrays[k+"_beam"]=w
            power=max(power,float(abs((abs(w)**2).sum(-1)-TX_POWER).max()))
    if power>1e-10 or sample_error>1e-6:raise ValueError((power,sample_error))
    name="original" if reference else "corrected"
    save_npz(folder/f"dev-scenarios-{name}.npz",**arrays)
    wfile=folder/"dev-wmmse.json"
    ctrl={} if not wfile.exists() else json.loads(wfile.read_bytes())["results"]["empirical256"]
    match=paired_maps([totals["mixed"]["new"]["map_wsr"]],ctrl["control" if reference else "score"]["map_wsr"]) if ctrl else None
    write_json(folder/f"dev-scenarios-{name}.json",dict(seed=seed,frames=pos,candidates=402,shortlist=54,
        elapsed_s=perf_counter()-start,rows=totals,max_power_error_w=power,max_sample_replay_error=sample_error,
        causal_mixed_vs_strong_same_64_draw_control=match,
        method="Identical anchors, old 196 beams, seeds, physical alternatives, 64 innovation draws, shortlist and learned scoring. Only mid is replaced for scenario proposal, objective, polishing and ranking."))
    print({k:(v["paired"]["model"],v["paired"]["difference"]) for k,v in totals.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference",action="store_true")
    p.add_argument("--seed",default=0,choices=[0,1,2],type=int);p.add_argument("--audit-reference",action="store_true")
    args=p.parse_args();run(args.reference,args.seed,args.audit_reference)
