"""Use train-fitted single-transmitter marginal rates to choose and combine local beams."""
import argparse
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.data import load_routes
from .v3_coordinate_field import evaluate_bank
from .v3_direction_eval import objective
from .v4_marginal import Margin, OUT, features
from .v4_null_eval import causal_inputs
from .v4_nulls import codebook, unit


SCALE = np.sqrt(TX_POWER)
TX = np.arange(8)


def estimate(net, history, draws, book, anchor, wt):
    prior, learned = [], []
    for block in np.array_split(book, max(1, int(np.ceil(book.shape[1]/40))), axis=1):
        x = features(history, draws, block, anchor, wt)
        with torch.inference_mode():
            corrected = net(torch.from_numpy(x)).numpy()
        prior.append((x[..., 0] * wt[:, None, :, None]).sum(-2))
        learned.append((corrected * wt[:, None, :, None]).sum(-2))
    return np.concatenate(prior, axis=1), np.concatenate(learned, axis=1)


def compose(net, history, draws, book, anchors, wt):
    pos = np.arange(len(wt))[:, None]
    pools = [anchors]
    for i in range(2):
        anchor = anchors[:, i]
        empirical, learned = estimate(net, history, draws, book, anchor, wt)
        for fraction in (0., .5, 1.):
            score = (1-fraction)*empirical + fraction*learned
            index = score.argmax(1)
            best = book[pos, index, TX[None]]
            gain = score[pos, index, TX[None]]
            ranked = np.argsort(np.argsort(-gain, axis=-1, kind='stable'), axis=-1)
            phase = (best.conj()*anchor).sum(-1, keepdims=True)
            best = best*np.where(abs(phase)>1e-14, phase/abs(phase).clip(1e-14), 1.)
            options = []
            for count in (1, 2, 4, 8):
                for step in (.35, 1.):
                    local = unit((1-step)*anchor + step*best)
                    options.append(np.where((ranked<count)[..., None], local, anchor))
            pools.append(np.stack(options, axis=1))
    return np.concatenate(pools, axis=1)


def policy(net, field, history, samples, wt, anchors):
    book = codebook(samples, wt, anchors)
    draws = samples[:, 1::4]
    proposals = compose(net, history, draws, book, anchors, wt)
    posterior, center, _ = objective(samples, wt)
    risk = posterior.evaluate(proposals, False)
    physical = proposals*SCALE
    errors = samples-center[:, None]
    calibration = evaluate_bank(field, history, center, errors, wt, physical)
    pos = np.arange(len(wt))
    mix = (risk+calibration)/2
    starts = np.stack([anchors[:, 0], anchors[:, 1], proposals[pos, risk.argmax(1)],
                      proposals[pos, mix.argmax(1)]], axis=1)
    extra = next(posterior.trajectories(starts, [128], all_starts=True))[1]
    pool = np.concatenate([physical, extra], axis=1)
    risk = np.concatenate([risk, posterior.evaluate(extra/SCALE, False)], axis=1)
    mix = np.concatenate([mix, .5*(risk[:, -extra.shape[1]:]+evaluate_bank(field, history, center, errors, wt, extra))], axis=1)
    # Credit for proposal generation under an identical final scoring rule, before common refinement.
    plain = np.r_[0:10, 26:34]
    full_learning = np.r_[0:2, 18:26, 42:50]
    choice = dict(anchor=np.zeros(len(wt), int), learned_starts=full_learning[mix[:, full_learning].argmax(1)],
                  empirical_starts=plain[mix[:, plain].argmax(1)], mixed=mix.argmax(1), wmmse=risk.argmax(1))
    return pool, choice


def run(seed, stride, alternatives, steps):
    start = perf_counter()
    torch.set_num_threads(2)
    h, weights, keys, worlds, anchors, field, files = causal_inputs(seed)
    folder = OUT / f's{stride}-a{alternatives}-t{steps}' / f'seed-{seed}'
    ck = folder / 'model.pt'
    data = torch.load(ck, weights_only=True, map_location='cpu')
    net = Margin(data['channels']).eval()
    net.load_state_dict(data['state'])
    offset = 0
    values, beams = {}, {}
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames, 13):
            sl = slice(offset, offset+len(fs))
            offset = sl.stop
            np.testing.assert_array_equal(keys[sl], [(r.map_id, r.route_id, f) for f in fs])
            pool, choice = policy(net, field, h[sl], worlds[sl], weights[sl].astype(float), anchors[sl])
            np.testing.assert_allclose((abs(pool)**2).sum(-1), TX_POWER, rtol=1e-8, atol=1e-11)
            # The physical next channel enters only after all causal decisions are fixed.
            for tag, index in choice.items():
                w = pool[np.arange(len(fs)), index]
                score = score_physical(r.h[fs], w, r.weights, r.noise_w)[1]
                values.setdefault(tag, []).append(score)
                beams.setdefault(tag, []).append(w)
            hs = np.broadcast_to(r.h[fs, None], (len(fs), pool.shape[1], 8, 8, 4))
            actual = score_physical(hs.reshape(-1,8,8,4), pool.reshape(-1,8,4), r.weights, r.noise_w)[1]
            values.setdefault('explicit_upper', []).append(actual.reshape(len(fs), -1).max(-1))
        print('marginal dev', seed, r.map_id, r.route_id, flush=True)
    assert offset == len(keys) == 624
    rows = {k: aggregate(*keys[:, :2].T, np.concatenate(v)) for k, v in values.items()}
    for k, b in beams.items():
        save_npz(folder/(k+'.npz'), map_id=keys[:, 0], route=keys[:, 1], frame=keys[:, 2],
                 beam=np.concatenate(b), wsr=np.concatenate(values[k]))
    write_json(folder/'dev.json', dict(rows=rows, seed=seed, frames=offset, explicit=pool.shape[1],
               seconds=perf_counter()-start, source_sha256={p.relative_to(ROOT).as_posix(): file_digest(p) for p in files+[ck]}))
    print(seed, {k: round(v['mean_wsr_bit_s_hz'], 5) for k, v in rows.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--alternatives', type=int, default=24)
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = p.parse_args()
    for seed in a.seeds:
        run(seed, a.stride, a.alternatives, a.steps)
