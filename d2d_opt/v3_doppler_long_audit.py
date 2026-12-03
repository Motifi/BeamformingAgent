"""Independent uninterrupted seven-start rollouts on three well-separated development frames per seed."""
from time import perf_counter

import numpy as np

from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import write_json
from .portfolio import ConditionalObjective,conventional,protected_candidates,top_candidates
from .v3_doppler_long_control import BASE,OUT


def run(seed):
    start=perf_counter()
    take=np.array([0,311,623])
    src=BASE/f"seed-{seed}"
    folder=OUT/f"seed-{seed}"
    with np.load(src/"posterior.npz") as z:ids,wt,h=(z[k][take] for k in ("ids","weights","samples"))
    with np.load(src/"gaussian320.npz") as z:gaussian=z["beam"][take]
    mu=h.mean(1)
    d=h-mu[:,None]
    cov=np.einsum("bsrti,bsrtj->brtij",d.conj(),d,optimize=True)/64
    obj=ConditionalObjective(mu,cov,wt,64,samples=h)
    top=top_candidates(obj,protected_candidates(mu,cov,wt),4)
    starts=np.concatenate([top,conventional(mu),gaussian[:,None]/np.sqrt(TX_POWER)],axis=1)
    details={}
    with np.load(folder/"all-starts.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"][take])
        for mark,w,condition in obj.trajectories(starts,[256,512,1024],all_starts=True):
            label="beam256" if mark==256 else f"all_beam{mark}"
            reference=z[label][take]
            project=lambda beam:beam[..., :,None]*beam[...,None,:].conj()/TX_POWER
            err=float(np.max(abs(project(reference)-project(w))))
            cond_diff=float(np.max(abs(z[f"all_condition{mark}"][take]-condition)))
            same=np.array_equal(condition.argmax(1),z[f"winner{mark}"][take])
            if err>.001 or cond_diff>.0001 or not same:raise ValueError(f"Uninterrupted trajectory mismatch at {mark}: {err}, {cond_diff}, {same}")
            details[mark]=dict(max_abs_tx_projector_difference=err,max_abs_conditional_wsr_difference=cond_diff,same_winner=bool(same))
    write_json(folder/"direct-audit.json",dict(seed=seed,ids=ids.tolist(),all_starts=7,
               direct="All seven starts in one uninterrupted 1024-step call.",checks=details,seconds=perf_counter()-start))
    print(seed,details,flush=True)


if __name__=="__main__":
    for seed in (0,1,2):run(seed)
