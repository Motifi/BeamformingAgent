"""Produce physical zero-forcing proposals directly from the raw K24 window and measure delivery."""
import argparse
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_history.baseline import save_npz, write_json
from d2d_history.data import history, load_routes
from .propagator_api import Propagator
from .v3_blend_runtime import BlendPolicy
from .v3_coordinate_runtime import hardware, percentiles
from .v3_direction_eval import objective
from .v3_doppler_control import solve_batch
from .v4_null_eval import OUT, SCALE, policy


class NullPolicy(BlendPolicy):
    def __init__(self, seed, mode):
        super().__init__(seed)
        self.receiver_local = mode == 'local'
        if self.receiver_local:
            from .v4_motion_api import ReceiverMotion
            self.local = ReceiverMotion(seed, mode='local')
            self.propagator = self.local.prior
        else:
            self.propagator = Propagator(seed)

    @torch.inference_mode()
    def __call__(self, raw, weights, noise, method):
        if method not in ('mixed', 'matched-wmmse'):
            raise ValueError(method)
        x, mu, cov, wt, initial = self.decode_and_anchor(raw, weights, noise)
        bank, rank, point, err = self.bank(x, mu, cov, wt, initial, noise)
        coord = self.coordinates(x, cov, wt, point, err, bank, rank)[0]
        cont = self.continuous(x, cov, wt, point, err, bank, rank)
        scenario = self.scenario_beam(x, wt, point, err, bank, np.stack([coord, cont], axis=1), noise)
        torch.set_num_threads(1)
        worlds = self.posterior(x, noise)
        torch.set_num_threads(2)
        anchor1 = self.compose(x, wt, worlds, self.long_wmmse(worlds, wt), scenario, 'learned-polished')
        torch.set_num_threads(1)
        estimate, reference = self.propagator(x, noise, normalized=True, return_reference=True)
        gain = np.sqrt(TX_POWER / np.broadcast_to(np.asarray(noise), (len(x),)))[:, None, None, None]
        worlds = worlds + ((estimate-reference)*gain)[:, None]
        torch.set_num_threads(2)
        warm, _ = solve_batch((worlds, wt))
        anchor2 = warm['empirical256']
        expected = objective(worlds, wt)[0]
        for steps in (768, 1024, 2048):
            _, anchor2, _ = next(expected.trajectories(anchor2[:, None]/SCALE, [steps]))
        if self.receiver_local:
            center = estimate*gain
            worlds = worlds + (self.local.correct(x, center)-center)[:, None]
        anchors = np.stack([anchor1, anchor2], axis=1)/SCALE
        _, beam, choices, _, _, _ = policy(x, wt, worlds, anchors, self.field)
        return np.ascontiguousarray(beam[np.arange(len(x)), choices[method]])


def run(seed, mode):
    torch.set_num_threads(2)
    p = NullPolicy(seed, mode)
    routes = load_routes('dev')
    folder = OUT.parent/'runtime'/mode/f'seed-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    method_names = ['mixed', 'matched-wmmse']
    def deliver(route, f, method):
        torch.cuda.synchronize()
        start = perf_counter()
        beam = p(history(route.h, f, 24)[None], route.weights[None], route.noise_w, method)
        torch.cuda.synchronize()
        return beam[0], 1000*(perf_counter()-start)
    for method in method_names:
        deliver(routes[0], 26, method)
    measured = {k: [] for k in method_names}
    before = hardware()
    for m, map_id in enumerate(sorted({r.map_id for r in routes})):
        route = next(r for r in routes if r.map_id == map_id and r.route_id == m%2)
        for method in method_names[::1 if (m+seed)%2==0 else -1]:
            f = 44
            beam, elapsed = deliver(route, f, method)
            v = score_physical(route.h[f:f+1], beam[None], route.weights, route.noise_w)[1][0]
            measured[method].append(((map_id, route.route_id, f), beam, elapsed, v))
            print(mode, seed, method, map_id, round(elapsed), flush=True)
    stats = {}
    for method, rows in measured.items():
        ids, beam, ms, wsr = (np.array(a) for a in zip(*rows))
        archive = OUT/('full-local' if mode=='local' else 'full')/f'seed-{seed}'/(method+'.npz')
        with np.load(archive) as z:
            keys = list(zip(z['map_id'], z['route'], z['frame']))
            ref = z['wsr'][[keys.index(tuple(k)) for k in ids]]
        save_npz(folder/(method+'.npz'), ids=ids, beam=beam, latency_ms=ms, wsr=wsr, protocol_batch_reference=ref)
        stats[method] = dict(**percentiles(ms), mean_batch_wsr_difference=float((wsr-ref).mean()),
                             max_abs_batch_wsr_difference=float(abs(wsr-ref).max()))
    write_json(folder/'summary.json', dict(seed=seed, mode=mode, methods=stats, hardware=before,
               sample='Eight maps, f44, alternating routes, warm batch one, raw physical input to CPU W; research processes concurrent.'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--mode', choices=['base','local'], required=True)
    a = p.parse_args()
    for seed in a.seeds:
        run(seed, a.mode)
