"""Locate residual error in high-power cross links and in the WSR ascent direction."""
import os
import argparse
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import numpy as np
from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import data_path,panel
from d2d_history.baseline import write_json
from .propagator_study import OUT,CONTROL,directional_loss


def objective_gradient(h,beam,weight):
    """Wirtinger derivative with respect to conjugate beam, projected per unit Tx sphere."""
    z=np.einsum("bsrtp,btp->bsrt",h,beam)
    q=abs(z)**2
    ii=np.arange(8)
    desired=q[:,:,ii,ii].copy()
    q[:,:,ii,ii]=0.
    interference=1+q.sum(-1);total=interference+desired
    deriv=np.broadcast_to((1/total-1/interference)[...,None],q.shape).copy()
    deriv[:,:,ii,ii]=1/total
    deriv*=weight[:,None,:,None]/np.log(2.)
    g=np.einsum("bsrt,bsrt,bsrtp->btp",deriv,z,h.conj())/h.shape[1]
    return g-(g*beam.conj()).sum(-1,keepdims=True)*beam


def scored(h,w,weight):
    q=abs(np.einsum("bsrtp,btp->bsrt",h,w))**2
    ii=np.arange(8);sig=q[:,:,ii,ii].copy();q[:,:,ii,ii]=0.
    return (np.log2(1+sig/(1+q.sum(-1)))*weight[:,None]).sum(-1).mean(1)


def run(seed):
    fold=OUT if seed==0 else OUT/f"seed-{seed}"
    ctrl=CONTROL.parent/f"seed-{seed}"
    with np.load(OUT/"dev.npz") as z:y,ids,weight=z["truth"],z["ids"],z["weights"]
    with np.load(fold/"dev-centers.npz") as z:base,new=z["base"],z["drift"];np.testing.assert_array_equal(ids,z["ids"])
    with np.load(ctrl/"posterior.npz") as z:old=z["samples"];weight=z["weights"];np.testing.assert_array_equal(ids,z["ids"])
    with np.load(ctrl/"empirical256.npz") as z:
        w=z["beam"]/np.sqrt(TX_POWER)
        np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1))
    gradient=[]
    for i in range(0,len(y),12):
        sl=slice(i,i+12);h=old[sl];delta=(new[sl]-base[sl])[:,None]
        gradient.append([objective_gradient(q,w[sl],weight[sl]) for q in (h,h+delta,y[sl,None])])
    g0,g1,gt=(np.concatenate(z,axis=0) for z in zip(*gradient))
    def geometry(a,b):
        dot=(a.conj()*b).sum((-1,-2)).real
        an=(abs(a)**2).sum((-1,-2))**.5;bn=(abs(b)**2).sum((-1,-2))**.5
        cos=dot/np.maximum(an*bn,1e-14)
        return dict(mean_frame_cosine=float(cos.mean()),median_frame_cosine=float(np.median(cos)),
                    positive_fraction=float((cos>0).mean()),root_mean_squared_magnitude=float(np.mean(an**2)**.5))
    # Central finite difference through a geodesic retraction checks the row-channel convention.
    generator=np.random.default_rng(293)
    test=generator.normal(size=w[:4].shape)+1j*generator.normal(size=w[:4].shape)
    test-=w[:4]*(test*w[:4].conj()).sum(-1,keepdims=True)
    unit=lambda a:a/np.linalg.norm(a,axis=-1,keepdims=True)
    t=1e-8
    fd=(scored(y[:4,None],unit(w[:4]+t*test),weight[:4])-scored(y[:4,None],unit(w[:4]-t*test),weight[:4]))/(2*t)
    theory=2*(gt[:4].conj()*test).sum((-1,-2)).real
    relative=float(np.max(abs(fd-theory)/(1+abs(theory))))
    if relative>1e-5:raise ValueError(("gradient check",relative))
    active=[]
    for m,r,path in panel("dev").entries:
        fs=ids[(ids[:,0]==m)&(ids[:,1]==r),2]
        with np.load(data_path(path)) as z:
            p=z["paths"];active.append((p[fs-1]>0)|(p[fs]>0))
    active=np.concatenate(active)&(~np.eye(8,dtype=bool))[None]
    power=(abs(base)**2).sum(-1)
    cutoff=float(np.percentile(power[active],90))
    direction0=directional_loss(base,y);direction1=directional_loss(new,y)
    actual=y.conj()[..., :,None]*y[...,None,:]
    gram=lambda p:((abs(p.conj()[..., :,None]*p[...,None,:]-actual)**2).sum((-1,-2)))
    e0=gram(base);e1=gram(new)
    proj=lambda p:abs(np.einsum("brtp,btp->brt",p,w))**2
    norm=lambda a:10*np.log10(1+a)
    leakage=norm(proj(y));l0=abs(norm(proj(base))-leakage);l1=abs(norm(proj(new))-leakage)
    rows={}
    for name,mask in (("high_decile",active&(power>=cutoff)),("other_nine_deciles",active&(power<cutoff))):
        rows[name]=dict(n=int(mask.sum()),direction_gain=float((direction0-direction1)[mask].mean()),
            original_gram_error_energy_fraction=float(e0[mask].sum()/e0[active].sum()),
            change_in_gram_error_pct=float(100*((e1[mask].sum()/e0[mask].sum())-1)),
            original_single_link_leakage_plus_noise_db_mae=float(l0[mask].mean()),
            new_single_link_leakage_plus_noise_db_mae=float(l1[mask].mean()))
    write_json(fold/"decision-sensitivity.json",dict(frames=len(ids),seed=seed,anchor="Frozen original empirical256 unit beams",
        gradient_convention="Sample-average log2 true WSR, horizontal/projection of Wirtinger gradient for independent Tx beams",
        finite_difference_max_rel_error=relative,old_vs_actual=geometry(g0,gt),new_vs_actual=geometry(g1,gt),
        gradient_change_vs_actual=geometry(g1-g0,gt),actual_vs_actual=geometry(gt,gt),
        forecast_power_decile_threshold=cutoff,group_stats=rows))
    print(rows,geometry(g1-g0,gt),relative,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",default=0,type=int,choices=[0,1,2]);run(p.parse_args().seed)
