"""Replay one saved development checkpoint, optionally measuring batch-one delivery."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.simulation import file_digest
from .data import PROTOCOL_ID, history, load_routes
from .forecast_encoding import ForecastEncoding
from .model import HistoryConfig
from .train import build_model, check_inference, predict, score_dev, write_json


def load_checkpoint(path):
    path = Path(path)
    result = json.loads((path.parent / 'metrics.json').read_bytes())
    if result['protocol'] != PROTOCOL_ID or result['checkpoint_sha256'] != file_digest(path):
        raise ValueError(f'Checkpoint disagrees with the run registration: {path}')
    data = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(HistoryConfig(**data['config']), 0)
    if data['revision'] != model.backbone.revision:
        raise ValueError('Pretrained revision differs')
    if data.get('encoding') == 'append_local_complex_ar':
        model.tokenizer = ForecastEncoding(model.tokenizer)
    elif data.get('encoding') is not None:
        raise ValueError('Unknown tokenizer')
    if data.get('head_variant') is not None:
        from .model_range import VARIANT, attach_logscale
        if data['head_variant'] != VARIANT:
            raise ValueError('Unknown solver-head variant')
        attach_logscale(model)
    model.tokenizer.load_state_dict(data['tokenizer'])
    model.head.load_state_dict(data['solver'])
    if data['adapters']:
        model.backbone.load_adapter_state_dict(data['adapters'])
    return model, result


def replay(path, latency=False):
    model, stored = load_checkpoint(path)
    routes = load_routes('dev')
    audit = check_inference(model,routes[0])
    audit['checkpoint_sha256'] = stored['checkpoint_sha256']
    write_json(Path(path).parent/'trained-inference-audit.json',audit)
    score = score_dev(model, routes)
    for field in ('wsr', 'first_wsr', 'cross_unit_gram_mse'):
        np.testing.assert_allclose(score[field], stored[field], atol=1e-5, rtol=1e-6)
    print(f'Replayed 624 frames: {score["wsr"]:.6f}, first {score["first_wsr"]:.6f}', flush=True)
    if latency:
        elapsed, scores = [], {}
        k = model.config.k
        r = routes[0]
        for _ in range(24):
            predict(model, history(r.h, r.frames[0], k), r.weights, r.noise_w)
        from d2d_beamforming.metrics import score_physical
        for r in routes:
            beams = []
            for f in r.frames:
                start = perf_counter()
                w = predict(model, history(r.h, f, k), r.weights, r.noise_w)
                elapsed.append(1000 * (perf_counter()-start))
                beams.append(w)
            scores[r.map_id, r.route_id] = score_physical(r.h[r.frames], np.stack(beams), r.weights, r.noise_w)[1].mean()
        from d2d_beamforming.metrics import mean_wsr_by_map
        p50, p95, p99 = np.percentile(elapsed, [50, 95, 99]).tolist()
        out = dict(protocol=PROTOCOL_ID, batch_size=1, frames=len(elapsed), warmups=24,
                   hardware=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                   scope='CPU window packing, host-to-device transfer, tokenizer, backbone, solver, CPU physical beam ready',
                   p50_ms=p50, p95_ms=p95, p99_ms=p99, on_time_rate=float(np.mean(np.array(elapsed)<=12)),
                   batch_one_wsr=mean_wsr_by_map(scores), samples_ms=elapsed)
        write_json(Path(path).parent/'latency-replay.json', out)
        print({k:v for k,v in out.items() if k!='samples_ms'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--latency', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.checkpoint, args.latency)
