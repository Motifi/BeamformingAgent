"""Retrospective path-count, direction, leakage and prospective risk diagnostics on development only."""
import json
import math
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
import numpy as np
from scipy.stats import rankdata
from d2d_beamforming.simulation import ROOT,TX_POWER,data_path,panel,file_digest
from d2d_history.baseline import aggregate,write_json
from .predict_doppler import fb_ar
from .propagator import guarded_phase
from .propagator_study import OUT,CONTROL,directional_loss
from .v3_beam_joint_bank import source


def auc(score,positive):
    positive=np.asarray(positive,bool)
    p=positive.sum();n=len(positive)-p
    if p==0 or n==0:return None
    return float((rankdata(score)[positive].sum()-p*(p+1)/2)/(p*n))


def run():
    cfg=json.loads((OUT/"fit.json").read_bytes());name=cfg["selected"]
    with np.load(OUT/"dev.npz") as d:truth,ids=d["truth"],d["ids"]
    with np.load(OUT/"dev-centers.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"]);center=z["base"];new=z[name]
    with np.load(CONTROL/"empirical256.npz") as z:
        np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1))
        beam=z["beam"]/math.sqrt(TX_POWER)
    x,hid,_,noise=source(0,"dev");np.testing.assert_array_equal(ids,hid)
    last=x[:,-1];back=fb_ar(x[:,:-1],4,1e-5)
    risk=np.sqrt(directional_loss(back,last))
    initial=[];final=[];prior_los=[];next_los=[];speeds=[];curvatures=[];geometry_step_error=[]
    p=panel("dev")
    for m,r,path in p.entries:
        mask=(ids[:,0]==m)&(ids[:,1]==r);fs=ids[mask,2].astype(int)
        with np.load(data_path(path),allow_pickle=False) as raw:
            cnt=raw["paths"];los=raw["los"];rx=raw["rx"].astype(float);v=raw["velocity"].astype(float)
            first=np.diff(rx,axis=0)
            initial.append(cnt[fs-1]);final.append(cnt[fs]);prior_los.append(los[fs-1]);next_los.append(los[fs])
            speeds.extend(np.linalg.norm(v,axis=-1).tolist())
            geometry_step_error.append(float(np.linalg.norm(first-v[None]*.012,axis=-1).max()))
            # Principal-range path phase acceleration of the geometric direct path, using coordinates for diagnosis only.
            distance=np.linalg.norm(rx[:,:,None]-raw["tx"][None,None],axis=-1)
            curvature=-2*np.pi*float(raw["carrier_hz"])/299792458*(distance[fs]-2*distance[fs-1]+distance[fs-2])
            direct=los[fs]&los[fs-1]&(cnt[fs]==1)&(cnt[fs-1]==1)
            curvatures.extend(abs(curvature[direct]).tolist())
    c0,c1,l0,l1=[np.concatenate(v) for v in (initial,final,prior_los,next_los)]
    cross=(~np.eye(8,dtype=bool))[None].repeat(len(x),0)
    radiated=lambda h:np.einsum("brtp,btp->brt",h,beam)
    y=truth*guarded_phase((truth.conj()*center).sum(-1,keepdims=True))
    u=center/np.maximum(np.linalg.norm(center,axis=-1,keepdims=True),1e-19)
    delta=y-center
    tangent=delta-u*(delta*u.conj()).sum(-1,keepdims=True)
    tangent_power=(abs(tangent)**2).sum(-1)
    projection_error=abs(radiated(delta))**2
    direct_loss=directional_loss(center,truth)
    real_p=abs(radiated(truth))**2
    base_p=abs(radiated(center))**2;new_p=abs(radiated(new))**2
    active=cross&((c0>0)|(c1>0));unchanged=c0==c1
    groups=dict(all_active=active,stable_count=active&unchanged,count_change=active&~unchanged,
                birth_or_full_loss=active&((c0==0)|(c1==0)),los_change=active&(l0!=l1),
                single_los_both=active&(c0==1)&(c1==1)&l0&l1,
                stable_multipath=active&unchanged&(c1>=2),chunk_boundary=active&(ids[:,2,None,None]%8==0),
                within_chunk=active&(ids[:,2,None,None]%8!=0))
    def fraction(a,use):
        return float(a[use].sum()/max(a[active].sum(),1e-18))
    summary={}
    for k,use in groups.items():
        number=int(use.sum())
        if not number:summary[k]=dict(n=0);continue
        summary[k]=dict(n=number,fraction_of_active=number/int(active.sum()),
               fraction_of_tangent_energy=fraction(tangent_power,use),
               fraction_of_projected_field_error_energy=fraction(projection_error,use),
               actual_direction_loss=float(direct_loss[use].mean()),
               median_direction_loss=float(np.median(direct_loss[use])),
               count_change_fraction=float(np.mean(~unchanged[use])),
               incoming_power_db_mae=(float(abs(10*np.log10((1+base_p[use])/(1+real_p[use]))).mean())),
               new_incoming_power_db_mae=float(abs(10*np.log10((1+new_p[use])/(1+real_p[use]))).mean()))
    allrx=lambda p:1+(p*cross).sum(-1)
    errbase=abs(10*np.log10(allrx(base_p)/allrx(real_p)));errnew=abs(10*np.log10(allrx(new_p)/allrx(real_p)))
    # Retrospective counterfactual correction swaps only the flagged links' predicted powers.
    # It measures what those links contribute at one fixed causal beam and is never ranked as a method.
    base_mae=float(errbase.mean())
    fixes={}
    for k in ("stable_count","count_change","birth_or_full_loss","single_los_both","stable_multipath"):
        oracle=np.where(groups[k],real_p,base_p)
        fixes[k]=float(abs(10*np.log10(allrx(oracle)/allrx(real_p))).mean())
    cutoff=np.quantile(direct_loss[active],.9)
    retrospective=dict(pathcount_change_auc=auc(risk[active],~unchanged[active]),
         top_decile_direction_error_auc=auc(risk[active],direct_loss[active]>=cutoff),target_decile_cutoff=float(cutoff),
         risk_formula="Previous one-step FB-AR4 directional error is measured at the latest available snapshot; no current or future path counts, coordinates or labels are supplied.")
    q=lambda a:np.percentile(a,[0,50,90,99,100]).tolist() if len(a) else []
    adjacent=(1-directional_loss(last,truth)).clip(0,1)**.5
    both=(c0>0)&(c1>0)
    adj_groups={k:dict(n=int((group&both).sum()),magnitude_port_direction_correlation_percentiles_10_50_90=np.percentile(adjacent[group&both],[10,50,90]).tolist())
                for k,group in groups.items() if (group&both).any()}
    report=dict(protocol=p.id,observation_protocol="mobile-d2d-sync-variable-history-v1",
                scope="8 development maps, 16 routes, 624 send frames. Geometry, LOS and path counts enter only retrospective strata.",
                links=int(cross.sum()),active_links=int(active.sum()),groups=summary,
                fixed_causal_beam="Frozen seed-0 shape50 WMMSE 256-iteration development beam",
                base_interference_plus_noise_db_mae=base_mae,new_interference_plus_noise_db_mae=float(errnew.mean()),
                retrospective_oracle_power_swap_db_mae=fixes,causal_risk_diagnostic=retrospective,
                velocity_m_s_percentiles=q(speeds),maximum_recorded_step_minus_constant_velocity_m=float(max(geometry_step_error)),
               observed_adjacent_four_port_direction=adj_groups,
                single_los_geometric_phase_acceleration_rad_per_frame_squared_percentiles=q(curvatures),
                physical_source="git cat-file -p a44491bb1c561cfa37649b818e6e4c1eecaa88cc, trace() and layout().")
    write_json(OUT/"physics.json",report)
    print("risks",retrospective,"groups",[(k,v["n"],v.get("fraction_of_tangent_energy")) for k,v in summary.items()],"I+N",base_mae,float(errnew.mean()),flush=True)


if __name__=="__main__":run()
