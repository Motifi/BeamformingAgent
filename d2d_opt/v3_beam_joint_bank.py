"""Build hidden-only same-posterior anchors with an audited leave-query-map-out innovation bank."""
import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER,file_digest
from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from .portfolio import conventional
from .v3_direction_api import JointDirections
from .v3_direction_eval import candidate_sets,objective
from .v3_beam_joint_solver import JointForty
from .v3_beam_train import MODEL,OLD,OUT


class TracedBank:
    def __init__(self,model):
        self.bank=model.bank;self.ids=model.ids;self.route=model.route;self.forbidden=None
        self.draws=0;self.sha=hashlib.sha256()

    def __getitem__(self,index):
        if self.forbidden is not None and (self.ids[index,0]==self.forbidden[:,None]).any():
            raise ValueError("Same-map future label entered retrieved innovations")
        if index.shape[1]!=64 or np.any(np.diff(np.sort(self.route[index],axis=-1),axis=-1)==0):
            raise ValueError("Expected 64 distinct training routes for every query")
        self.draws+=index.size;self.sha.update(np.asarray(index,dtype="<i8").tobytes())
        return self.bank[index]


def source(seed,split):
    if split=="train":
        folder=OUT/"source-history"/f"seed-{seed}"
        with np.load(folder/"system.npz") as z:ids=z["ids"];w=z["weights"];noise=z["noise"].astype(float)
        x=np.load(folder/"history.npy",mmap_mode="r")
    else:
        file=OLD/("rank-transfer-"+MODEL)/f"seed-{seed}/hidden-decoded.npz"
        with np.load(file) as z:x=z["history_norm"];ids=z["ids"];w=z["weights"]
        noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in load_routes("dev")])
    return x,ids,w,noise


def prepare(seed,split,stride,width):
    x,ids,w,noise=source(seed,split);n=len(ids)
    folder=OUT/"joint40"/f"seed-{seed}"/split;folder.mkdir(parents=True,exist_ok=True)
    def storage(name,shape,dtype):
        path=folder/(name+".npy")
        return np.lib.format.open_memmap(path,"r+" if path.exists() else "w+",dtype,(n,*shape))
    done=storage("valid",(),"bool")
    fields={k:storage(k,shape,"complex64") for k,shape in (("mu",(8,8,4)),("cov",(8,8,4,4)),("anchor",(8,4)),("innov",(16,8,8,4)))}
    idx=np.arange(n)
    if split=="train":
        idx=idx[(ids[:,2]-ids[:,2].min())%stride==0]
    idx=idx[~done[idx]]
    if len(idx)==0:return
    np.save(folder/"ids.npy",ids)
    model=JointDirections(seed);tracer=TracedBank(model);model.bank=tracer
    torch.set_num_threads(1);solver=JointForty()
    def prep(j):
        forbidden=ids[j,0] if split=="train" else None;tracer.forbidden=forbidden
        point,err=model.posterior(x[j],noise_w=noise[j],normalized=True,exclude_train_map=forbidden)
        gain=np.sqrt(TX_POWER/noise[j])
        return point*gain[:,None,None,None],err*gain[:,None,None,None,None],w[j].astype(float)
    batches=[idx[i:i+width] for i in range(0,len(idx),width)]
    audit=[];tic=perf_counter();count=0
    with ThreadPoolExecutor(1) as executor:
        pending=executor.submit(prep,batches[0])
        for i,j in enumerate(batches):
            point,err,wt=pending.result()
            if i+1<len(batches):pending=executor.submit(prep,batches[i+1])
            data=[torch.from_numpy(np.ascontiguousarray(q)).cuda() for q in (point,err,wt)]
            anchor,allw,score=solver(*data)
            if i in (0,1):
                # Independently score the physical CPU 40 proposals on identical innovations.
                m,e,y=point[:2],err[:2],wt[:2]
                cpu,k=candidate_sets(m,e,y,conventional(m)*math.sqrt(TX_POWER))
                sc=objective(m[:,None]+e[:,1::2],y)[0].evaluate(cpu[:,:k]/math.sqrt(TX_POWER),False)
                best=cpu[np.arange(len(m)),sc.argmax(-1)]/math.sqrt(TX_POWER)
                ga=anchor[:len(m)].cpu().numpy()
                diff=abs(sc.max(-1)-score[:len(m)].max(-1).values.cpu().numpy())
                proj=lambda v:v[..., :,None]*v[...,None,:].conj()
                row=dict(max_winning_empirical_difference=float(diff.max()),max_winning_projector_difference=float(abs(proj(ga)-proj(best)).max()))
                if row["max_winning_empirical_difference"]>.005:
                    raise ValueError(f"GPU joint solver differs materially {row}")
                audit.append(row)
            fields["mu"][j]=point
            center=err-err.mean(1,keepdims=True)
            fields["cov"][j]=np.einsum("bsrti,bsrtj->brtij",center.conj(),center,optimize=True)/64.
            fields["anchor"][j]=anchor.cpu().numpy()
            fields["innov"][j]=err[:,1::4]
            done[j]=True;count+=len(j)
            if i%40==0:print("anchors",seed,split,count,len(idx),round(perf_counter()-tic,1),flush=True)
    for arr in (*fields.values(),done):arr.flush()
    out=dict(seed=seed,split=split,available=int(done.sum()),added=count,seconds=perf_counter()-tic,
         map_exclusion_checked=(split=="train"),retrieved_innovations=tracer.draws,donor_indices_sha256=tracer.sha.hexdigest(),
         source_sha256=file_digest(Path(__file__)),gpu_solver_sha256=file_digest(Path(__file__).with_name("v3_beam_joint_solver.py")),
         cpu_numerical_checks=audit,inputs="K24 decoded final hidden-state history, decoded weights, system noise; excluded map IDs enter only the training donor filter.")
    write_json(folder/f"stride{stride}-through{int(done.sum())}.json",out)
    print("ready",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",nargs="+",type=int,default=[0])
    p.add_argument("--splits",nargs="+",choices=("train","dev"),default=["dev","train"])
    p.add_argument("--stride",type=int,default=4);p.add_argument("--batch",type=int,default=6);a=p.parse_args()
    for seed in a.seeds:
        for split in a.splits:prepare(seed,split,a.stride,a.batch)
