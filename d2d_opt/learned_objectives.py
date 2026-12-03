"""Compare conditional objectives on identical frozen forecasts, start candidates and updates."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .learned import protected_starts,refine,unit
from .learned_sample import SampledRefinement


def run(path,counts,device):
    with np.load(path/"dev-posterior.npz") as z:
        mean,cov,weights,noise=(z[k] for k in ("mean","covariance","weights","noise_w"))
        keys=list(zip(z["map_id"],z["route"],z["send_frame"]))
    routes=load_routes("dev")
    assert keys==[(r.map_id,r.route_id,f) for r in routes for f in r.frames]
    samplers={count:SampledRefinement(count).to(device) for count in counts}
    all_scores={count:[] for count in [0,*counts]}
    elapsed={count:0. for count in all_scores}
    z=0
    ix=torch.arange(8,device=device)
    with torch.inference_mode():
        for route in routes:
            for fs in np.array_split(route.frames,5):
                sel=slice(z,z+len(fs))
                scale=(TX_POWER/noise[sel])**.5
                mu=torch.as_tensor(mean[sel]*scale[:,None,None,None],device=device,dtype=torch.complex128)
                c=torch.as_tensor(cov[sel]*scale[:,None,None,None,None]**2,device=device,dtype=torch.complex128)
                weight=torch.as_tensor(weights[sel],device=device,dtype=torch.float64)
                q=mu.conj().unsqueeze(-1)*mu.unsqueeze(-2)+c
                direct=mu[:,ix,ix].conj()
                outgoing=q.sum(1)-q[:,ix,ix]
                reg=unit(torch.linalg.solve(outgoing+torch.eye(4,device=device),direct.unsqueeze(-1)).squeeze(-1))
                starts=torch.cat([torch.stack([unit(direct),reg],dim=1),protected_starts(q,mu,weight,4)],dim=1)
                for count in all_scores:
                    start=perf_counter()
                    w,s=(samplers[count](mu,c,weight,starts,12) if count else refine(q,mu,weight,starts,12,True))
                    best=(w[torch.arange(len(w),device=device),s.argmax(1)]*math.sqrt(TX_POWER)).cpu().numpy()
                    elapsed[count]+=perf_counter()-start
                    scores=score_physical(route.h[fs],best,route.weights,route.noise_w)[1]
                    all_scores[count].extend(scores)
                z+=len(fs)
    m,r,_=np.asarray(keys).T
    summary={count:aggregate(m,r,np.asarray(v)) for count,v in all_scores.items()}
    diff={count:paired_maps([summary[count]["map_wsr"]],summary[0]["map_wsr"]) for count in counts}
    write_json(path/("objectives-"+"-".join(map(str,counts))+".json"),
               dict(frames=len(keys),steps=12,starts="Identical moment top four protected starts, MRT and regularized leakage.",
                    device=device,refinement_seconds=elapsed,arms=summary,paired_vs_moment=diff))
    print({n:r["mean_wsr_bit_s_hz"] for n,r in summary.items()},elapsed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--samples",type=int,nargs="+",default=[8,16])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.folder,a.samples,a.device)
