"""Controlled history encoding experiment using the same pretrained model and head."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from d2d_beamforming.simulation import ROOT, file_digest
from d2d_inkling.wsr import wsr_terms
from .data import PROTOCOL_ID, load_routes
from .model import HistoryConfig, MAX_HISTORY, gram_error, snapshot_features
from .train import OUT, batch_data, build_model, check_inference, score_dev, write_json


def ar_forecast(h):
    """Complex ridge AR(K/2), independent per link, shared coefficients across ports."""
    k = h.shape[1]
    if k == 1:
        return h[:, -1]
    order = k // 2
    x = h.permute(0, 2, 3, 1, 4).to(torch.complex128)
    taps = torch.stack([x[..., order - j - 1:k - j - 1, :] for j in range(order)], dim=-1)
    design = taps.flatten(-3, -2)
    response = x[..., order:, :].flatten(-2).unsqueeze(-1)
    gram = design.mH @ design
    ridge = (0.001 * gram.diagonal(dim1=-2, dim2=-1).real.mean(-1)).clamp_min(1e-40)
    regularized = gram + ridge[..., None, None] * torch.eye(order, device=x.device)
    coeff = torch.linalg.solve(regularized, design.mH @ response)
    predicted = (x[..., -order:, :].flip((-2,)).transpose(-1, -2) @ coeff).squeeze(-1)
    peak = torch.linalg.vector_norm(x, dim=-1).amax(-1)
    norm = torch.linalg.vector_norm(predicted, dim=-1).clamp_min(1e-35)
    return (predicted * (2 * peak / norm).clamp_max(1)[..., None]).to(h.dtype)


class ForecastEncoding(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def forward(self, h, weights, noise):
        x = torch.cat((h, ar_forecast(h)[:, None]), dim=1)
        if h.shape[1] < MAX_HISTORY:
            return self.tokenizer(x, weights, noise)
        # Retain all 24 observed slots plus the estimate. Extend the bank of lag
        # projections one step to the left by linear extrapolation of W0,W1.
        # This adds no fitted parameters and keeps the estimate at its usual lag.
        tok = self.tokenizer
        features = snapshot_features(x, noise).permute(0, 2, 3, 1, 4)
        first_layer = tok.history[0]
        lag_weights = first_layer.weight.reshape(first_layer.out_features, MAX_HISTORY, -1)
        oldest_weight = 2 * lag_weights[:, 0] - lag_weights[:, 1]
        history_sum = first_layer(features[..., 1:, :].flatten(-2))
        history_sum = history_sum + F.linear(features[..., 0, :], oldest_weight)
        links = tok.history[2](tok.history[1](history_sum)) + tok.latest(features[..., -1, :])
        count = h.shape[0]
        ids = tok.diagonal.expand(count,8,8).unsqueeze(-1)
        wr = weights[:, :, None, None].expand(-1,-1,8,-1)
        wt = weights[:, None, :, None].expand(-1,8,-1,-1)
        link_tokens = tok.links(torch.cat((links,ids,wr,wt),-1)).flatten(1,2)
        rx = tok.rx(torch.cat((links.mean(2),weights.unsqueeze(-1)),-1))
        tx = tok.tx(torch.cat((links.mean(1),weights.unsqueeze(-1)),-1))
        return torch.cat((link_tokens,rx,tx),1)


def run(k, seed, train, dev, steps, auxiliary):
    batch = 16
    cfg = HistoryConfig(k, auxiliary=auxiliary)
    name = f'k{k:02d}-ar-frozen-aux{auxiliary:g}-s{steps}-b{batch}'
    directory = OUT / name / f'seed-{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, seed)
    model.tokenizer = ForecastEncoding(model.tokenizer)
    params = list(model.tokenizer.parameters()) + list(model.head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    keys = np.array([(r, f) for r, route in enumerate(train) for f in route.frames], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = batch * steps
    order = np.concatenate([rng.permutation(len(keys)) for _ in range((draws+len(keys)-1)//len(keys))])[:draws]
    schedule = keys[order]
    source = Path(__file__).resolve()
    config = dict(protocol=PROTOCOL_ID, model=asdict(cfg), encoding='append_local_complex_ar', seed=seed,
                  steps=steps, batch=batch, optimizer='AdamW', task_lr=3e-4, weight_decay=.01,
                  ridge=.001, order=k//2, grad_clip=1, schedule_sha256=hashlib.sha256(schedule.astype('<i8').tobytes()).hexdigest(),
                  source_sha256={name: file_digest(source.with_name(name)) for name in
                    (source.name, 'train.py', 'model.py')})
    control = OUT / name.replace('-ar-', '-') / f'seed-{seed}' / 'config.json'
    if control.exists():
        ref = json.loads(control.read_bytes())
        if config['schedule_sha256'] != ref['schedule_sha256']:
            raise ValueError('Sampling differs from the matched plain encoding')
    if (directory/'metrics.json').exists():
        prior = json.loads((directory/'config.json').read_bytes())
        old_source = prior['source_sha256'][source.name]
        if (ROOT/'results/history-v1/source-snapshots'/f'{old_source}.zip').is_file():
            config['source_sha256'][source.name] = old_source
        if prior != config:
            raise ValueError('Conflicting completed experiment')
        return
    write_json(directory/'config.json', config)
    write_json(directory/'audit.json', check_inference(model, dev[0]))
    torch.cuda.reset_peak_memory_stats()
    wall = perf_counter()
    cost = 0.
    curve = []
    for step in range(steps+1):
        if step in (0, steps//4, steps//2, steps):
            dev_score = score_dev(model, dev, directory if step == steps else None)
            seen = schedule[:step*batch]
            curve.append(dict(step=step, seconds_training=cost, unique_frames=len(np.unique(order[:len(seen)])),
                              unique_routes=len(np.unique(seen[:,0])), draws=len(seen),
                              wall_seconds=perf_counter()-wall,
                              unique_maps=len({train[i].map_id for i in np.unique(seen[:,0])}), **dev_score))
            write_json(directory/'curve.json', curve)
            print(name, seed, step, dev_score['wsr'], flush=True)
        if step == steps:
            break
        t = perf_counter()
        h, weights, noise, target = batch_data(train, schedule[step*batch:(step+1)*batch], k)
        opt.zero_grad(set_to_none=True)
        if auxiliary:
            w, gram = model(h, weights, noise, return_gram=True)
            extra = auxiliary * gram_error(gram, target)
        else:
            w, extra = model(h, weights, noise), 0.
        loss = -wsr_terms(target, w, weights, noise)[1].mean() + extra
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        float(loss.detach())
        cost += perf_counter() - t
    tmp = directory/'checkpoint.tmp'
    torch.save(dict(tokenizer=model.tokenizer.state_dict(), solver=model.head.state_dict(), adapters={},
                    config=asdict(cfg), encoding=config['encoding'], revision=model.backbone.revision), tmp)
    tmp.replace(directory/'checkpoint.pt')
    write_json(directory/'metrics.json', dict(protocol=PROTOCOL_ID, seed=seed, model=asdict(cfg),
               encoding=config['encoding'], checkpoint_sha256=file_digest(directory/'checkpoint.pt'),
               peak_allocated_bytes=torch.cuda.max_memory_allocated(), trainable=sum(p.numel() for p in params),
               backbone=model.backbone.describe(), device=torch.cuda.get_device_name(), **curve[-1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, choices=[1,4,8,16,24], nargs='+', required=True)
    parser.add_argument('--steps', type=int, choices=[512,4096], default=512)
    parser.add_argument('--auxiliary', type=float, choices=[0.,8.], default=0.)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, dev = load_routes('train'), load_routes('dev')
    for seed in args.seeds:
        for k in args.k:
            run(k, seed, train, dev, args.steps, args.auxiliary)
