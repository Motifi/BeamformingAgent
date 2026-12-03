"""Replay all training alternatives from one final hidden tensor per development window."""
import argparse
import json
import math
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,TX_POWER,file_digest
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes
from .confirmation_engine import Method
from .v3_beam_field import FieldGenerator
from .v3_beam_train import MODEL,OLD,OUT


@torch.no_grad()
def run(seed):
    spec=json.loads((OLD/"confirmation/lock.json").read_bytes())["spec"]
    old=Method(spec["method"],seed)
    src=OLD/("rank-transfer-"+MODEL)/f"seed-{seed}"
    with np.load(src/"hidden-decoded.npz") as z:
        ids=z["ids"];ref={k:z[k] for k in ("history_norm","mean_norm","cov_norm","weights")}
    bank=src/"n32-s8-multiple-matched/ranked.npz"
    if file_digest(bank)!=spec["dev_reference"][str(seed)]["sha256"]:raise ValueError("Changed old causal anchor")
    with np.load(bank) as z: archived=z["beam"]
    nets={}
    for name in ("field-t1536-h9","teacher-wsr-t1536","teacher-teacher-t1536"):
        net=FieldGenerator(9).cuda().eval()
        net.load_state_dict(torch.load(OUT/name/f"seed-{seed}/head.pt",weights_only=True,map_location="cpu"));nets[name]=net
    weights=[];hits=0;off=0;start=perf_counter();scores={k:[] for k in nets};beams={k:[] for k in nets}
    worst=dict.fromkeys(ref,0.)
    for r in load_routes("dev"):
        for fs in np.array_split(r.frames,5):
            sl=slice(off,off+len(fs));off=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            h=torch.from_numpy(batch(r,24,fs).astype(np.complex64)).cuda()
            wt=torch.tensor(np.tile(r.weights,(len(h),1)),device="cuda",dtype=torch.float32)
            n=torch.full((len(h),),r.noise_w,device="cuda",dtype=torch.float32)
            z=old.model.encode(h,wt,n)
            ctx=z[:,1::2].reshape(len(h),8,8,-1)
            f=old.mod.decode(z,old.model.head.final_norm,old.model.head.features)
            rows=torch.view_as_complex(f[...,:-4].reshape(len(h),8,8,-1,4,2).contiguous())
            rows=rows*torch.expm1(8*f[...,-4:-3]).unsqueeze(-2)
            mu,cov,w=old.model.head.posterior(z)
            decoded=(rows[...,:24,:].permute(0,3,1,2,4).cpu().numpy(),mu.cpu().numpy(),cov.cpu().numpy(),w.cpu().numpy())
            equal=True
            for key,value in zip(ref,decoded):
                equal=equal and np.array_equal(value,ref[key][sl])
                worst[key]=max(worst[key],float(abs(value-ref[key][sl]).max()))
            if equal:
                hits+=len(fs);anchor=archived[sl]
            else:
                anchor=old.rank((decoded[0],decoded[1].astype(complex),decoded[2].astype(complex),decoded[3].astype(float)))
            units=torch.tensor(anchor/math.sqrt(TX_POWER),device="cuda",dtype=torch.complex64)
            for name,net in nets.items():
                proposals,pred=net(ctx.half(),rows[...,20:,:],mu,cov,w,units)
                choice=(pred*w[:,None]).sum(-1).argmax(-1)
                selected=proposals[torch.arange(len(fs),device="cuda"),choice].cpu().numpy()*math.sqrt(TX_POWER)
                # Target is first used after the decision and returned physical beam.
                scores[name].extend(score_physical(r.h[fs],selected,r.weights,r.noise_w)[1])
                beams[name].extend(selected)
    result={};data=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2])
    for name,seq in scores.items():
        current=np.asarray(seq); b=np.asarray(beams[name])
        with np.load(OUT/name/f"seed-{seed}/frames.npz") as z: previous=z["ranked_wsr"]
        agg=aggregate(ids[:,0],ids[:,1],current)
        result[name]=dict(score=agg,max_cached_frame_difference=float(abs(current-previous).max()),mean_cached_difference=float((current-previous).mean()),
                          max_tx_power_error_w=float(abs((abs(b)**2).sum(-1)-TX_POWER).max()))
        data[name+"_beam"]=b;data[name+"_wsr"]=current
    dest=OUT/"matched-raw-replay"/f"seed-{seed}";dest.mkdir(parents=True,exist_ok=True)
    save_npz(dest/"frames.npz",**data)
    write_json(dest/"summary.json",dict(seed=seed,frames=off,registered_partition="split each route into five chronological chunks",
            same_decoded_history_posterior_weight_exact_frames=hits,max_old_decoder_difference=worst,seconds=perf_counter()-start,
            anchoring="Reuse the old causal winner only when all four decoded tensors equal its recorded inputs bit for bit. Otherwise run its ranker on the actual shared final hidden-state decode.",methods=result))
    print(seed,hits,worst,{k:v["score"]["mean_wsr_bit_s_hz"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);a=p.parse_args()
    torch.set_num_threads(1)
    for s in a.seeds:run(s)
