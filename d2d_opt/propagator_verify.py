"""Verify causal replay, identical baseline center, and projected residual improvement by group."""
from pathlib import Path
import numpy as np
from d2d_history.baseline import write_json
from d2d_history.data import history,load_routes
from d2d_beamforming.simulation import TX_POWER,data_path,panel
from .propagator_api import Propagator
from .propagator_study import OUT,CONTROL,directional_loss
from .v3_beam_joint_bank import source
from .v3_direction_api import JointDirections
from .v3_local_risk_api import recolor_innovations
from .v3_spatial_modes import phase_align,predict_modes


def run():
    model=Propagator();x,ids,wt,noise=source(0,"dev")
    ix=np.linspace(0,len(ids)-1,12,dtype=int)
    output,ref=model(x[ix],noise[ix],normalized=True,return_reference=True)
    gain=np.sqrt(TX_POWER/noise[ix])[:,None,None,None]
    with np.load(OUT/"dev-centers.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        observed=float(abs(output*gain-z[model.variant][ix]).max())
        observed_base=float(abs(ref*gain-z["base"][ix]).max())
        prior=z["base"];new=z[model.variant]
    joint=JointDirections(0)
    p,e=joint.posterior(x[ix],noise_w=noise[ix],normalized=True)
    p*=gain;e*=gain[:,None]
    # Use the old independent phase-alignment and body of the registered control.
    dp=phase_align(model.prior(x[ix],noise_w=noise[ix],normalized=True)*gain,p)
    weak=phase_align(predict_modes(x[ix]),p)
    mid=.5*dp+.25*(p+weak)
    mid_error=float(abs(mid-ref*gain).max())
    restored=mid[:,None]+recolor_innovations(x[ix],mid,e,history_normalized=True,posterior_normalized=True,method="shape50")
    with np.load(CONTROL/"posterior.npz") as z:archive=float(abs(restored-z["samples"][ix]).max())
    rel=lambda a,b:float((abs(a-b)/(1+abs(b))).max())
    if observed>1e-5 or rel(ref*gain,mid)>2e-7:
        raise ValueError((observed,observed_base,mid_error))
    check=np.arange(2)
    delta=model.correction(x[ix[check]],noise[ix[check]],normalized=True,output_normalized=True)
    masked_norm=np.maximum(np.linalg.norm(mid[check],axis=-1)*np.linalg.norm(delta,axis=-1),1e-10)
    tangent=float(np.max(abs((mid[check].conj()*delta).sum(-1))/masked_norm))
    physical=x[ix[check]]/gain[check,None]
    external=p[check]*np.exp(.32j)
    external_delta=model.correction(physical,noise[ix[check]],center=external/gain[check])
    in_gauge=model.correction(x[ix[check]],noise[ix[check]],normalized=True,center=p[check],output_normalized=True)
    gauge_difference=rel(external_delta*gain[check],in_gauge*np.exp(.32j))
    if tangent>2e-4 or gauge_difference>1e-5:
        raise ValueError((tangent,gauge_difference))
    route=load_routes("dev")[0];f=int(route.frames[0]);data=route.h.copy()
    obs=history(data,f,24)
    point_before=model(obs[None],route.noise_w)
    data[f:]=0.
    point_after=model(history(data,f,24)[None],route.noise_w)
    mutated=float(abs(point_before-point_after).max())
    reversed_error=float(abs(model(obs[None,::-1],route.noise_w)-point_before).max())
    if mutated!=0 or reversed_error<=0:raise ValueError((mutated,reversed_error))
    with np.load(OUT/"dev.npz") as z:truth=z["truth"]
    olds=directional_loss(prior,truth);news=directional_loss(new,truth)
    rows=[];new_counts=[]
    for m,r,path in panel("dev").entries:
        fs=ids[(ids[:,0]==m)&(ids[:,1]==r),2]
        with np.load(data_path(path)) as z:rows.append(z["paths"][fs-1]);new_counts.append(z["paths"][fs])
    a,b=np.concatenate(rows),np.concatenate(new_counts)
    active=((a>0)|(b>0))&(~np.eye(8,dtype=bool))[None]
    pred_power=(abs(prior)**2).sum(-1)
    hi=pred_power>=np.percentile(pred_power[active],90)
    bins={"active_cross":active,"target_nonzero_cross":(b>0)&(~np.eye(8,dtype=bool))[None],
          "same_path_count_active":active&(a==b),"changed_path_count":active&(a!=b),"high_predicted_power":active&hi,"other_predicted_power":active&~hi}
    result={}
    for label,g in bins.items():
        n=int(g.sum())
        result[label]=dict(n=n,prior_direction_loss=float(olds[g].mean()),new_direction_loss=float(news[g].mean()),
                           delta=float((news[g]-olds[g]).mean()))
    write_json(OUT/"causal-verification.json",dict(verified_frames=len(ix),input="24 decoded complex snapshots and noise; API has no label, geometry, clock phase or path-count argument",
               max_normalized_csi_new_replay_error=observed,max_normalized_csi_prior_replay_error=observed_base,
               independent_prior_max_abs_error=mid_error,independent_prior_max_relative_error=rel(mid,ref*gain),
               max_normalized_tangent_inner_product=tangent,physical_normalized_external_gauge_error=gauge_difference,
               zeroing_all_future_csi_max_physical_error=mutated,reversing_history_max_physical_change=reversed_error,
               independent_original_64_samples_max_error=archive,per_group_direction= result))
    print("check",observed,observed_base,mid_error,archive,result,flush=True)


if __name__=="__main__":run()
