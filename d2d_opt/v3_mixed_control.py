"""Give the strong stochastic WMMSE the same blended spatial direction forecast."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from .v3_direction_api import JointDirections
from .v3_direction_control import solve_batch
from .v3_spatial_eval import BASE,MODEL
from .v3_spatial_modes import phase_align,predict_modes


OUT=BASE.parent/'optimization-v3/mixed-control'


def run(seed,workers):
    started=perf_counter()
    direction=JointDirections(seed)
    src=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz'
    with np.load(src,allow_pickle=False) as z:
        keys=z['ids'];history=z['history_norm'];weights=z['weights'].astype(float)
    samples={mode:[] for mode in ('blended','mixture')}
    dev=load_routes('dev')
    k=0
    for r in dev:
        for fs in np.array_split(r.frames,5):
            sl=slice(k,k+len(fs));k=sl.stop
            np.testing.assert_array_equal(keys[sl],[(r.map_id,r.route_id,f) for f in fs])
            x=history[sl]
            point,err=direction.posterior(x,noise_w=r.noise_w,normalized=True)
            scale=np.sqrt(TX_POWER/r.noise_w)
            point*=scale;err*=scale
            space=phase_align(predict_modes(x),point)
            blend=.5*(point+space)
            samples['blended'].append(blend[:,None]+err)
            # Stratify complete training-route innovations over the three centers.
            # The learned, intermediate and spatial means have weights 1/4, 1/2, 1/4.
            assignment=np.arange(err.shape[1])%4
            centers=np.where(assignment[None,:,None,None,None]==0,point[:,None],blend[:,None])
            centers=np.where(assignment[None,:,None,None,None]==3,space[:,None],centers)
            samples['mixture'].append(centers+err)
    assert k==624
    out=OUT/f'seed-{seed}';out.mkdir(parents=True,exist_ok=True)
    for mode,pieces in samples.items():
        h=np.concatenate(pieces)
        jobs=[(h[j:j+12],weights[j:j+12]) for j in range(0,k,12)]
        if workers==1: answers=[solve_batch(t) for t in jobs]
        else:
            with ProcessPoolExecutor(workers) as pool:answers=list(pool.map(solve_batch,jobs))
        stats={}
        for tag in ('gaussian320','empirical0','empirical16','empirical64','empirical128'):
            beam=np.concatenate([a[tag] for a in answers])
            wsr=[];i=0
            for r in dev:
                end=i+len(r.frames)
                wsr.extend(score_physical(r.h[r.frames],beam[i:end],r.weights,r.noise_w)[1]);i=end
            stats[tag]=aggregate(*keys[:,:2].T,np.asarray(wsr))
            save_npz(out/f'{mode}-{tag}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=beam,wsr=wsr)
        write_json(out/f'{mode}.json',dict(seed=seed,frames=k,draws=64,rows=stats,elapsed_cumulative=perf_counter()-started,
            control='Gaussian 320 iterations and six starts; seven-start 64-sample WMMSE including the Gaussian solution.'))
        print(seed,mode,{key:round(s['mean_wsr_bit_s_hz'],5) for key,s in stats.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    for seed in args.seeds:run(seed,args.workers)
