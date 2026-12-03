"""Measure batch-one delivery of the unchanged K8 checkpoint with a captured decoder."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.data import PROTOCOL_ID, history, load_routes
from d2d_history.replay import load_checkpoint
from d2d_history.train import predict, write_json


MODEL_ROOT = ROOT / 'results/history-v1/model/k08-ar-logscale-frozen-aux8-s4096-b16'
OUT = ROOT / 'results/optimization-v2/delivery'


class CapturedDecoder(torch.nn.Module):
    """Replay the full pretrained decoder on one fresh 80-token embedding tensor."""
    def __init__(self, decoder, example):
        super().__init__()
        self.decoder = decoder
        self.input_buffer = example.detach().clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                decoder(self.input_buffer)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            self.output_buffer = decoder(self.input_buffer)

    def forward(self, embeds):
        if embeds.shape != self.input_buffer.shape or embeds.dtype != self.input_buffer.dtype:
            raise ValueError('Captured decoder received an incompatible token tensor')
        self.input_buffer.copy_(embeds)
        self.graph.replay()
        return self.output_buffer


def prepare_graph(model, route):
    example = history(route.h, route.frames[0], model.config.k)
    captured = []
    handle = model.backbone.register_forward_pre_hook(lambda _, xs: captured.append(xs[0].detach().clone()))
    try:
        predict(model, example, route.weights, route.noise_w)
    finally:
        handle.remove()
    with torch.inference_mode():
        model.backbone = CapturedDecoder(model.backbone, captured[0])


def measure(model, routes, limit):
    route = routes[0]
    for f in route.frames[:24]:
        predict(model, history(route.h, f, model.config.k), route.weights, route.noise_w)
    elapsed, beams, keys, by_route = [], [], [], {}
    for route in routes:
        frames = route.frames if not limit else route.frames[:max(0,limit-len(elapsed))]
        if not len(frames):
            break
        chosen = []
        for f in frames:
            start = perf_counter()
            beam = predict(model, history(route.h, f, model.config.k), route.weights, route.noise_w)
            elapsed.append(1000*(perf_counter()-start))
            chosen.append(beam)
            keys.append((route.map_id, route.route_id, int(f)))
        arr = np.stack(chosen)
        beams.extend(chosen)
        by_route[route.map_id,route.route_id] = float(score_physical(route.h[frames],arr,route.weights,route.noise_w)[1].mean())
    ms = np.asarray(elapsed)
    quantiles = np.percentile(ms,[50,95,99]).tolist()
    return dict(calls=len(ms),warmups=24,wsr=mean_wsr_by_map(by_route),p50_ms=quantiles[0],p95_ms=quantiles[1],
                p99_ms=quantiles[2],on_time_calls=int((ms<=12).sum()),on_time_rate=float((ms<=12).mean())), np.stack(beams), np.asarray(keys), ms


def run(seed, limit):
    ckpt = MODEL_ROOT / f'seed-{seed}' / 'checkpoint.pt'
    routes = load_routes('dev')
    model, stored = load_checkpoint(ckpt)
    eager, ref, keys, eager_ms = measure(model,routes,limit)
    graph_start = perf_counter()
    prepare_graph(model,routes[0])
    torch.cuda.synchronize()
    setup = perf_counter()-graph_start
    graph, beams, graph_keys, graph_ms = measure(model,routes,limit)
    np.testing.assert_array_equal(keys,graph_keys)
    result = dict(protocol=PROTOCOL_ID,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  checkpoint_sha256=stored['checkpoint_sha256'],source_sha256=file_digest(Path(__file__)),
                  seed=seed,panel='dev',batch=1,scope='CPU window packing through CPU physical beam ready',
                  eager=eager,captured_decoder=graph,graph_setup_seconds=setup,
                  max_abs_beam_diff=float(abs(beams-ref).max()),wsr_diff=graph['wsr']-eager['wsr'])
    print(json.dumps(result),flush=True)
    location = OUT / ('probe' if limit else 'full') / f'seed-{seed}'
    location.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(location/'frames.npz',keys=keys,eager=ref,graph=beams,eager_ms=eager_ms,graph_ms=graph_ms)
    write_json(location/'summary.json',result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--limit',type=int,default=0,help='probe only, score this many development frames')
    args=parser.parse_args()
    torch.set_num_threads(2)
    for seed in args.seeds:
        run(seed,args.limit)
