"""Learn the conditional receiver-rate change from replacing a single transmitter's beam."""
import argparse
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import ROOT
from d2d_history.baseline import save_npz, write_json
from d2d_history.data import load_routes
from .v3_beam_joint_bank import source
from .v3_direction_eval import objective
from .v4_nulls import codebook, powers, unit


OUT = ROOT / 'results/optimization-v4/marginal'
TRAIN = ROOT / 'results/optimization-v3/beam/joint40/seed-0/train'
EYE = np.eye(8, dtype=bool)
LAGS = [1, 2, 3, 4, 8, 16, 24]


def marginal_power(channels, options, anchor):
    """Return [B,C,S,R,T] single-Tx rate changes and incumbent powers, in unit-noise units."""
    new = powers(channels, options)
    old = powers(channels, anchor[:, None])[:, 0]
    signal = old.diagonal(axis1=-2, axis2=-1)
    cross = np.where(EYE, 0., old)
    interference = 1. + cross.sum(-1)
    # Direct summation matters when a single strong interferer dominates the denominator.
    others = 1. + np.stack([cross[..., np.arange(8) != t].sum(-1) for t in range(8)], axis=-1)
    denominator = others[:, None] + np.where(EYE, 0., new)
    numerator = np.where(EYE, new, signal[:, None, :, :, None])
    old_rate = np.log1p(signal / interference) / np.log(2.)
    delta = np.log1p(numerator / denominator) / np.log(2.) - old_rate[:, None, :, :, None]
    return delta, new, old, interference


def features(history, worlds, options, anchor, weights):
    delta, new, old, interference = marginal_power(worlds, options, anchor)
    mean, spread = delta.mean(2), delta.std(2)
    past, _, _, _ = marginal_power(history[:, -np.array(LAGS)], options, anchor)
    align = np.abs((options * anchor[:, None].conj()).sum(-1)).clip(0, 1)
    log_new = np.log1p(new)
    log_old = np.log1p(old)
    relative = log_new - log_old[:, None]
    cols = [mean, spread, delta.min(2), delta.max(2), (delta > 0).mean(2),
            relative.mean(2), relative.std(2), log_old.mean(1)[:, None],
            np.log1p(interference).mean(1)[:, None, :, None],
            np.log1p(old.diagonal(axis1=-2, axis2=-1)).mean(1)[:, None, :, None],
            np.sqrt(1 - align**2)[:, :, None], weights[:, None, :, None], EYE[None, None]]
    cols.extend(past[:, :, i] for i in range(len(LAGS)))
    packed = np.stack(np.broadcast_arrays(*cols), axis=-1).astype('float32')
    if not np.isfinite(packed).all():
        raise ValueError('Nonfinite marginal feature')
    return packed


class Margin(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(channels, 48), nn.LayerNorm(48), nn.SiLU(),
                                     nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, x):
        x = x.float()
        # Scale by the size of this proposed change. Identical directions give exactly zero gain.
        scale = x[..., 1] + .25 * x[..., 0].abs() + .1 * x[..., 10]
        y = torch.asinh(x)
        return x[..., 0] + scale * self.encoder(y).squeeze(-1).tanh() * 2.


def make_training(stride, alternatives):
    start = perf_counter()
    hist, ids, weights, _ = source(0, 'train')
    arr = {k: np.load(TRAIN / (k + '.npy'), mmap_mode='r') for k in ('valid', 'ids', 'mu', 'innov', 'anchor')}
    np.testing.assert_array_equal(ids, arr['ids'])
    rng = np.random.default_rng(7145)
    folder = OUT / f'train-{stride}-{alternatives}'
    folder.mkdir(parents=True, exist_ok=True)
    off = frames = 0
    for r in load_routes('train'):
        idx = np.arange(off, off + len(r.frames), stride)
        off += len(r.frames)
        fs = r.frames[::stride]
        np.testing.assert_array_equal(ids[idx], [(r.map_id, r.route_id, f) for f in fs])
        if not arr['valid'][idx].all():
            raise ValueError('Missing training anchors')
        s = (arr['mu'][idx, None] + arr['innov'][idx]).astype(complex)
        wt = weights[idx].astype(float)
        initial = unit(arr['anchor'][idx].astype(complex))
        polished = next(objective(s, wt)[0].trajectories(initial[:, None], [32], all_starts=True))[1][:, 0] / np.sqrt(TX_POWER)
        anchors = np.stack([initial, polished], axis=1)
        anchor = anchors[np.arange(len(s)), rng.integers(2, size=len(s))]
        bank = codebook(s, wt, anchors)
        # One distinct uniform subset per frame and transmitter; always include both physical anchors.
        indices = rng.integers(2, bank.shape[1], size=(len(s), alternatives, 8))
        indices[:, 0] = 0
        indices[:, 1] = 1
        options = bank[np.arange(len(s))[:, None, None], indices, np.arange(8)[None, None]]
        feat = features(hist[idx].astype(complex), s, options, anchor, wt)
        truth = r.h[fs].astype(complex) * np.sqrt(TX_POWER / r.noise_w)
        label = marginal_power(truth[:, None], options, anchor)[0][:, :, 0]
        save_npz(folder / f'{r.map_id}-{r.route_id}.npz', x=feat.astype('float16'),
                 y=label.astype('float32'), w=wt.astype('float32'), ids=ids[idx])
        frames += len(idx)
        if frames % 240 == 0:
            print('marginals', frames, flush=True)
    assert off == len(ids) == 12480
    write_json(folder / 'summary.json', dict(training_frames=frames, maps=160, alternatives=alternatives,
               seconds=perf_counter()-start, donor_map_exclusion=True, lags=LAGS,
               anchor='Training-map-excluded joint posterior 40-start anchor plus a 32-step refinement.'))


def fit(stride, alternatives, steps, seeds):
    folder = OUT / f'train-{stride}-{alternatives}'
    if not (folder / 'summary.json').is_file():
        raise ValueError('Training bank incomplete')
    rows = []
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as z:
            rows.append([z[k] for k in ('x', 'y', 'w', 'ids')])
    x, label, weights, ids = [torch.from_numpy(np.concatenate(a)) for a in zip(*rows)]
    del rows
    assert ids[:, 0].unique().numel() == 160
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    for seed in seeds:
        start = perf_counter()
        torch.manual_seed(seed)
        m = Margin(x.shape[-1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.01)
        rng = np.random.default_rng(443813 + seed)
        batch = 8
        order = np.concatenate([rng.permutation(len(x)) for _ in range(1 + steps*batch//len(x))])
        curve = []
        for step in range(steps):
            idx = order[step*batch:(step+1)*batch]
            inputs, target, w = (v[idx].to(device) for v in (x, label, weights))
            pred = m(inputs)
            # Give small local alternatives a learnable scale, with mild attenuation of extreme tails.
            scale = (.15 + inputs[..., 1].float() + .25 * inputs[..., 0].float().abs()).detach()
            err = (pred - target) / scale.sqrt()
            weighted = ((pred-target)*w[:, None, :, None]).sum(-2)
            rank = weighted - weighted.mean(1, keepdim=True)
            loss = F.smooth_l1_loss(err, torch.zeros_like(err), beta=.2) + .25*F.smooth_l1_loss(rank, torch.zeros_like(rank), beta=.25)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.)
            opt.step()
            if (step+1) % 64 == 0:
                curve.append([step+1, float(loss.detach())])
        out = OUT / f's{stride}-a{alternatives}-t{steps}' / f'seed-{seed}'
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(channels=x.shape[-1], state=m.cpu().state_dict()), out / 'model.pt')
        write_json(out / 'fit.json', dict(seed=seed, steps=steps, unique_train_frames=len(np.unique(order[:steps*batch])),
                   available_frames=len(x), frame_draws=steps*batch, curve=curve, seconds=perf_counter()-start,
                   source_history='seed-0 decoded full backbone hidden states and train-map-excluded donor bank'))
        print('trained', seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'fit'])
    p.add_argument('--stride', type=int, default=8)
    p.add_argument('--alternatives', type=int, default=24)
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = p.parse_args()
    if a.action == 'prepare':
        make_training(a.stride, a.alternatives)
    else:
        fit(a.stride, a.alternatives, a.steps, a.seeds)
