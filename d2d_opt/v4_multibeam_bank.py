"""Recreate the causal 402-beam starting bank for beam-space generation, development only."""
import argparse
import os
from time import perf_counter
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import save_npz,write_json
from d2d_history.data import load_routes
from .v3_full_rank import generate,load_beam,JointDirections,DopplerPoint,phase_align,predict_modes
from .v3_spatial_eval import BASE,MODEL
from .v4_multibeam_train import OUT,V3


def run(seed):
    start=perf_counter();dest=OUT/"banks"/f"seed-{seed}";dest.mkdir(parents=True,exist_ok=True)
    source=BASE/f"rank-transfer-{MODEL}/seed-{seed}/hidden-decoded.npz"
    with np.load(source) as z:xall,wtall,ids=(z[k] for k in ("history_norm","weights","ids"))
    with np.load(V3/f"mixed-solver/seed-{seed}/candidates.npz") as z:
        old=z["beam"];np.testing.assert_array_equal(ids,z["ids"])
    anchors=np.stack([load_beam(V3/f"{key}/seed-{seed}/{name}.npz",ids) for key,name in
        (("coordinate-field","expanded-0.5"),("continuous","mixed"))],1)
    jd=JointDirections(seed);dp=DopplerPoint(seed);torch.set_num_threads(2)
    rows=[];pos=0
    for route in load_routes("dev"):
        for fs in np.array_split(route.frames,10):
            sl=slice(pos,pos+len(fs));pos=sl.stop
            np.testing.assert_array_equal(ids[sl],[(route.map_id,route.route_id,f) for f in fs])
            x=xall[sl];wt=wtall[sl].astype(float);gain=np.sqrt(TX_POWER/route.noise_w)
            point,errors=jd.posterior(x,noise_w=route.noise_w,normalized=True);point*=gain;errors*=gain
            dop=phase_align(dp(x,noise_w=route.noise_w,normalized=True)*gain,point)
            spatial=phase_align(predict_modes(x),point)
            pool=generate(x,wt,point,errors,dop,spatial,old[sl],anchors[sl])[0]
            rows.append(pool)
        print("BANK",seed,pos,round(perf_counter()-start),flush=True)
    save_npz(dest/"development.npz",ids=ids,beam=np.concatenate(rows))
    write_json(dest/"receipt.json",dict(seed=seed,frames=pos,beams=402,wall_seconds=perf_counter()-start,
        inputs="Seed-matched frozen hidden histories, endpoint beams, retrieved train innovations. No target used to generate the bank."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,default=0);run(p.parse_args().seed)
