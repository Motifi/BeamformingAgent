"""Development-only calibration of projected deep-null power and receiver-rate sensitivity."""
from .v4_conditional_eval import OUT, V3, OLD, POWER, ConditionalNull, CROSS, candidate_bank, load_routes
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import write_json
from pathlib import Path
import numpy as np


def run():
    cal=ConditionalNull()
    routes=load_routes("dev")
    truth=np.concatenate([r.h[r.frames].astype(complex)*(POWER/np.sqrt(r.noise_w)) for r in routes])
    wt=np.concatenate([np.broadcast_to(r.weights,(len(r.frames),8)) for r in routes])
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    cells={}
    for seed in (0,1,2):
        with np.load(OLD/f"seed-{seed}/hidden-decoded.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            x=z["history_norm"]
        with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            scenario=z["samples"]
        _,anchors=candidate_bank(seed,ids);beam=anchors/POWER
        for start in range(0,len(ids),8):
            sl=slice(start,start+8);b=beam[sl];w=scenario[sl];p=w.mean(1)
            shift,shape,ctx=cal.adapt(x[sl],w,anchors[sl])
            # Freeze all predicted distributions before accessing true link powers.
            sims={"empirical":w,"both-half":w+.5*shift[:,None]+.5*shape}
            projected={k:np.log1p(abs((h*b[:,None,None]).sum(-1))**2) for k,h in sims.items()}
            power=abs((truth[sl]*b[:,None]).sum(-1))**2
            logp=np.log1p(power)
            direct=power.diagonal(axis1=-2,axis2=-1)
            interference=1.+(power*CROSS[None]).sum(-1)
            # d WSR / d log(1+P_cross), after scoring only, per receiver and cross transmitter.
            sensitivity=(wt[sl]*direct/(interference*(interference+direct)*np.log(2.)))[:,:,None]*(1.+power)
            valid=CROSS[None]&(np.linalg.norm(p,axis=-1)>.02)&(ctx["depth"]<.05)
            for key,loge in projected.items():
                bins=cells.setdefault(key,[])
                lower,upper=np.quantile(loge,[.1,.9],axis=1)
                err=abs(np.log1p(np.expm1(loge).mean(1))-logp)
                sort=np.sort(loge,axis=1)
                ranks=(2*np.arange(1,65)-65)/64**2
                crps=np.abs(loge-logp[:,None]).mean(1)-np.einsum("bsrt,s->brt",sort,ranks)
                event=power<=1
                probability=(loge<=np.log(2.)).mean(1)
                bins.append([valid.sum(),err[valid].sum(),sensitivity[valid].sum(),
                             (err*sensitivity)[valid].sum(),crps[valid].sum(),
                             ((logp>=lower)&(logp<=upper))[valid].sum(),(logp>upper)[valid].sum(),
                             ((probability-event)**2)[valid].sum()])
    report={}
    for key,parts in cells.items():
        n,mae,weight,wmae,crps,coverage,above,brier=np.sum(parts,axis=0)
        report[key]=dict(deep_null_link_instances=int(n),log1p_power_mae=mae/n,sensitivity_weighted_mae=wmae/weight,
                         log_power_crps=crps/n,central_80_coverage=coverage/n,above_90th_quantile=above/n,
                         brier_for_interference_below_noise=brier/n)
    write_json(OUT/"null-calibration.json",dict(results=report,source_sha256=file_digest(Path(__file__)),
               strata="Realized-link sensitivity is post-hoc annotation, never supplied to ranking or inference."))
    print(report)


if __name__=="__main__":
    run()
