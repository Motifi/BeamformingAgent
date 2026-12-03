"""Estimate per-link uncertainty using a causal backtest within the input window."""
import argparse
import json
from time import perf_counter

from .predict_study import (GRID, LARGE, OUT, PROTOCOL_ID, ROOT, aggregate, batch,
                            digest, load_routes, paired_maps, parallel_solve, predict,
                            save_npz, write_json)
import numpy as np
from d2d_history.baseline_predictor import link_features


BOUNDARIES = np.array([1e-7, 1e-5, .001, .01, .1])


def phase_residual(pred, observed):
    overlap = (observed.conj() * pred).sum(-1)
    return observed * np.exp(1j * np.angle(overlap))[..., None] - pred


def conditioning(x, params):
    group, ramp, scale = link_features(x)
    family, *settings = params
    if family in ('ar','fb'):
        settings[0] = min(settings[0], x.shape[1] - 2)
    prior_pred = predict(x[:, :-1], (family, *settings))
    prev_error = phase_residual(prior_pred, x[:, -1])
    ratio = (abs(prev_error)**2).sum(-1) / np.maximum(scale, 1e-35)
    subgroup = group * (len(BOUNDARIES) + 1) + np.searchsorted(BOUNDARIES, ratio)
    return subgroup, ramp, scale


def fit_calibration(train, k, params):
    nb = len(BOUNDARIES) + 1
    counts = np.zeros(10 * nb, np.int64)
    sums = np.zeros((len(counts), 4, 4), np.complex128)
    for r in train:
        x = batch(r, k, r.frames)
        group, ramp, scale = conditioning(x, params)
        err = phase_residual(predict(x, params), r.h[r.frames]) * ramp.conj()
        residual = err / np.sqrt(np.maximum(scale[..., None], 1e-35))
        residual *= np.minimum(1., 2 / np.maximum(np.linalg.norm(residual, axis=-1), 1e-35))[..., None]
        for g in np.unique(group):
            values = residual[(group == g) & (scale > 1e-35)]
            counts[g] += len(values)
            sums[g] += values.conj().T @ values
    parent_counts = counts.reshape(10, nb).sum(1)
    parent_sums = sums.reshape(10, nb, 4, 4).sum(1)
    parent = parent_sums / np.maximum(1, parent_counts)[:, None, None]
    covariance = (sums + 12 * np.repeat(parent, nb, axis=0)) / (counts[:, None, None] + 12)
    return covariance, counts


def posterior(x, params, groups):
    g, ramp, scale = conditioning(x, params)
    return (predict(x, params), groups[g] * ramp[..., :, None].conj() * ramp[..., None, :]
            * scale[..., None, None])


def run(k, params):
    start = perf_counter()
    ident = '-'.join(map(str, params))
    folder = OUT/f'k{k}-{ident}-backtest-risk'
    folder.mkdir(parents=True, exist_ok=True)
    cov, counts = fit_calibration(load_routes('train'), k, params)
    chunks = []
    for r in load_routes('dev'):
        x = batch(r, k, r.frames)
        mean, covariance = posterior(x, params, cov)
        chunks.append(dict(map_id=np.full(len(x), r.map_id), route=np.full(len(x), r.route_id),
                           frame=r.frames, mean=mean, covariance=covariance, truth=r.h[r.frames],
                           weights=np.broadcast_to(r.weights, (len(x), 8)), noise_w=np.full(len(x), r.noise_w)))
    data = {key:np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
    use = (data['frame'] - 25) % 7 == 0
    sample = {key:a[use] for key,a in data.items()}
    grid = []
    for inflation in (.015625, .0625, .25, 1.):
        solved = parallel_solve(sample, inflation, GRID)
        grid.append(dict(inflation=inflation, **aggregate(sample['map_id'], sample['route'], solved['wsr'])))
    selected = max(grid, key=lambda s:s['mean_wsr_bit_s_hz'])['inflation']
    save_npz(folder/'calibration.npz', covariance=cov, counts=counts, boundaries=BOUNDARIES, inflation=selected)
    frozen = {key:data[key] for key in ('map_id','route','frame','mean','weights','noise_w')}
    save_npz(folder/'dev-posterior.npz', protocol_id=PROTOCOL_ID, covariance=data['covariance'] * selected, **frozen)
    res = parallel_solve(data, selected, LARGE)
    score = aggregate(data['map_id'], data['route'], res['wsr'])
    base = json.loads((ROOT/f'results/history-v1/baseline/k{k}/summary.json').read_bytes())
    prior = json.loads((OUT/f'k{k}-{ident}/summary.json').read_bytes())
    diffs = {key:paired_maps([score['map_wsr']], ref['map_wsr']) for key,ref in [('registered', base), ('point_and_old_risk', prior)]}
    save_npz(folder/'dev-beams.npz', protocol_id=PROTOCOL_ID, **{key:data[key] for key in ('map_id','route','frame')}, **res)
    write_json(folder/'summary.json', dict(protocol_id=PROTOCOL_ID, k=k, params=params, grid=grid, train_link_counts=counts.tolist(),
                 calibration=selected, dev_frames=len(data['frame']), budget=LARGE, grid_budget=GRID, grid_frames=int(use.sum()),
                 posterior_sha256=digest(folder/'dev-posterior.npz'), beam_sha256=digest(folder/'dev-beams.npz'),
                 calibration_sha256=digest(folder/'calibration.npz'), seconds=perf_counter()-start, paired=diffs, **score))
    print(k, ident, score['mean_wsr_bit_s_hz'], diffs['point_and_old_risk']['ci95'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--k', type=int, required=True, choices=(4,8,16,24))
    p.add_argument('--params', type=json.loads, required=True)
    a = p.parse_args()
    run(a.k, a.params)
