"""Prepare beam-specific link power histories for learning conditional receiver rates."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import batch, save_npz, write_json
from d2d_history.data import load_routes
from .predict_risk import posterior
from .rate_rank import proposals, projections, rate
from .v3_spatial_eval import BASE, MODEL
from .v3_spatial_modes import _forecast_modes


OUT=BASE.parent/'optimization-v3'/'projection'
CAL=BASE/'prediction/k24-multiscale-2.0-1e-05-backtest-risk/calibration.npz'


def link_features(history, mean, covariance, beams):
    """Evaluate only candidate beams and observable history, in noise-normalized units."""
    unit=beams/np.sqrt(TX_POWER)
    series=np.einsum('blrtp,bctp->bcrtl',history,unit,optimize=True)
    predicted=np.einsum('brtp,bctp->bcrt',mean,unit,optimize=True)
    variance=np.einsum('bcti,brtij,bctj->bcrt',unit.conj(),covariance,unit,optimize=True).real.clip(0)
    log_power=lambda a: np.log1p(abs(a)**2)
    values=[log_power(predicted),np.log1p(variance)]
    row_power=(abs(mean)**2).sum(-1)[:,None]
    values.append(np.broadcast_to(np.log1p(row_power),predicted.shape))
    for age in (1,2,3,4,6,8,12,16,24):
        values.append(log_power(series[...,-age]))
    for width,order in ((6,2),(12,3),(21,5)):
        estimate=_forecast_modes(series[...,-width:],order)
        previous=_forecast_modes(series[...,-width-1:-1],order)
        values.extend([log_power(estimate),log_power(estimate-predicted),
                       log_power(series[...,-1]-previous)])
    base=np.log1p(abs(predicted)**2+variance)
    return np.stack(values,axis=-1).clip(0,40).astype(np.float16),base.astype(np.float32)


def labels(truth, beams):
    power=projections(truth,beams/np.sqrt(TX_POWER))
    return np.log1p(power).astype(np.float16),rate(power).astype(np.float32)


def prepare_train(stride):
    started=perf_counter()
    with np.load(CAL,allow_pickle=False) as cal:
        groups,inflation=cal['covariance'],float(cal['inflation'])
    out=OUT/f'train-s{stride}'
    out.mkdir(parents=True,exist_ok=True)
    count=0
    for route in load_routes('train'):
        frames=route.frames[::stride]
        dest=out/f'{route.map_id}-{route.route_id}.npz'
        if dest.exists():
            with np.load(dest) as z:
                np.testing.assert_array_equal(z['frames'],frames)
            count+=len(frames)
            continue
        history=batch(route,24,frames)
        scale=np.sqrt(TX_POWER/route.noise_w)
        mean,cov=posterior(history,('multiscale',2.,1e-5),groups)
        mean=mean*scale
        cov=cov*(scale**2*inflation)
        weights=np.tile(route.weights,(len(frames),1))
        beams=proposals(mean,cov,weights,16,3)[1]
        features,base=link_features(history*scale,mean,cov,beams)
        y,rates=labels(route.h[frames].astype(complex)*scale,beams)
        save_npz(dest,features=features,base=base,power=y,rates=rates,weights=weights.astype(np.float32),frames=frames)
        count+=len(frames)
        if (route.route_id==0 and count%100<10):print('train',count,flush=True)
    write_json(out/'summary.json',dict(frames=count,training_routes=320,stride=stride,seconds=perf_counter()-started,
               k=24,candidates=14,inputs='Chronological beam-projected complex history, covariance and row power in noise units. Labels use future channel.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stride',type=int,default=8)
    prepare_train(parser.parse_args().stride)
