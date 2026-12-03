"""Deliver the complete learned-polished or matched-WMMSE W[8,4] from a physical K24 window."""
from time import perf_counter
START = perf_counter()
from .v3_scenario_runtime import ScenarioPolicy, replay as replay_scenario
from .v3_coordinate_runtime import OUT, comparison, hardware, percentiles, python_cpu_times
import argparse
from pathlib import Path
import numpy as np
import psutil
import torch
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import batch, save_npz, write_json
from d2d_history.data import PROTOCOL_ID, history, load_routes
from .v3_beam_blend import line, OUT as ARCHIVE
from .v3_coordinate_field import evaluate_bank, local_search
from .v3_direction_eval import objective
from .v3_doppler_control import solve_batch
from .v3_local_risk_api import recolor_innovations
from .v3_spatial_modes import phase_align, predict_modes

POWER = np.sqrt(TX_POWER)
METHODS = ("learned-polished", "matched-wmmse")
MAPS = (2000, 2001, 2004, 2006, 2100, 2101, 2104, 2106)


class BlendPolicy(ScenarioPolicy):
    def posterior(self, x, noise):
        gain = np.sqrt(TX_POWER/noise)
        point, errors = self.joint.posterior(x, noise_w=noise, normalized=True)
        point *= gain
        errors *= gain
        doppler = phase_align(self.doppler(x, noise_w=noise, normalized=True)*gain, point)
        spatial = phase_align(predict_modes(x), point)
        mid = .5*doppler + .25*(point+spatial)
        local = recolor_innovations(x, mid, errors, history_normalized=True,
                                    posterior_normalized=True, method="shape50")
        return mid[:, None] + local

    @staticmethod
    def long_wmmse(worlds, weights):
        starts, _ = solve_batch((worlds, weights))
        expected = objective(worlds, weights)[0]
        # Preserve the independently restarted, 256-step winner and the original checkpoints.
        for _, issued, _ in expected.trajectories(starts["empirical256"][:, None]/POWER, [256, 768]):
            pass
        return issued

    def compose(self, x, weights, worlds, control, model, method):
        mean = worlds.mean(1)
        errors = worlds-mean[:, None]
        bank = line(control, model)
        pos, tx = np.arange(len(x)), np.arange(8)
        expected = objective(worlds, weights)[0]
        _, learned_power = evaluate_bank(self.field, x, mean, errors, weights, bank, return_power=True)
        scenario_power = abs(np.einsum("bsrtp,bctp->bcsrt", worlds[:, 3::4], bank/POWER, optimize=True))**2
        composed = []
        for j in pos:
            combinations = np.concatenate([local_search(p[j], weights[j], np.array([1, 3, 5]))
                                           for p in (learned_power, scenario_power)])
            composed.append(bank[j, combinations, tx[None, :]])
        pool = np.concatenate([bank, np.stack(composed)], axis=1)
        empirical = expected.evaluate(pool/POWER, False)
        calibrated = evaluate_bank(self.field, x, mean, errors, weights, pool)
        learned_start = (empirical+calibrated).argmax(1)
        starts = np.stack([pool[:, 1], pool[:, 5], pool[pos, empirical.argmax(1)],
                           pool[pos, learned_start]], axis=1)
        polished = next(expected.trajectories(starts/POWER, [128], all_starts=True))[1]
        after = expected.evaluate(polished/POWER, False)
        if method == "matched-wmmse":
            scores = np.concatenate([empirical, after], axis=1)
        elif method == "learned-polished":
            calibrated_after = evaluate_bank(self.field, x, mean, errors, weights, polished)
            scores = np.concatenate([.5*(empirical+calibrated), .5*(after+calibrated_after)], axis=1)
        else:
            raise ValueError(method)
        return np.ascontiguousarray(np.concatenate([pool, polished], axis=1)[pos, scores.argmax(1)])

    @torch.inference_mode()
    def __call__(self, observation, weights, noise, method):
        started = perf_counter()
        x, mu, cov, wt, anchors = self.decode_and_anchor(observation, weights, noise)
        bank, rank, point, err = self.bank(x, mu, cov, wt, anchors, noise)
        coordinate = self.coordinates(x, cov, wt, point, err, bank, rank)[0]
        continuous = self.continuous(x, cov, wt, point, err, bank, rank)
        scenario = self.scenario_beam(x, wt, point, err, bank, np.stack([coordinate, continuous], axis=1), noise)
        anchored = perf_counter()
        # The control archive fitted/evaluated this posterior with one Torch CPU thread.
        torch.set_num_threads(1)
        worlds = self.posterior(x, noise)
        torch.set_num_threads(2)
        drawn = perf_counter()
        control = self.long_wmmse(worlds, wt)
        solved = perf_counter()
        issued = self.compose(x, wt, worlds, control, scenario, method)
        end = perf_counter()
        self.last_stage_ms = 1000*np.diff([started, anchored, drawn, solved, end])
        return issued


def audit(policy, route, gold, folder):
    """39-frame scenario path and original first 12-window WMMSE block, then final 4-frame blend blocks."""
    model = replay_scenario(policy, route)[:12]
    x_rows, weight_rows = [], []
    for fs in np.array_split(route.frames, 5)[:2]:
        w = np.broadcast_to(route.weights, (len(fs), 8)).copy()
        x, _, _, wt = policy.hidden.read_hidden(batch(route, 24, fs), w, route.noise_w)
        x_rows.append(x)
        weight_rows.append(wt)
    x, wt = np.concatenate(x_rows)[:12], np.concatenate(weight_rows)[:12]
    torch.set_num_threads(1)
    parts = np.array_split(np.arange(12), 3)
    worlds = np.concatenate([policy.posterior(x[ix], route.noise_w) for ix in parts])
    torch.set_num_threads(2)
    controls = policy.long_wmmse(worlds, wt)
    results, outputs = {}, {}
    ids = np.array([(route.map_id, route.route_id, f) for f in route.frames[:12]])
    src = OUT.parent/"doppler/scenario-control"/f"seed-{policy.seed}"
    with np.load(src/"posterior.npz") as z:
        np.testing.assert_array_equal(z["ids"][:12], ids)
        posterior_error = float(np.max(abs(worlds-z["samples"][:12])))
    for method in METHODS:
        w = np.concatenate([policy.compose(x[ix], wt[ix], worlds[ix], controls[ix], model[ix], method)
                            for ix in parts])
        actual = score_physical(route.h[route.frames[:12]], w, route.weights, route.noise_w)[1]
        old, scores, keys = gold[method]
        np.testing.assert_array_equal(ids, keys[:12])
        results[method] = comparison(w, old[:12], actual, scores[:12])
        outputs[method] = w
    with np.load(src.parent/"extended"/f"seed-{policy.seed}"/"winner-1024.npz") as z:
        control_error = float(np.max(abs(controls-z["beam"][:12])))
    with np.load(OUT.parent/"scenarios"/f"seed-{policy.seed}"/"mixed.npz") as z:
        scenario_error = float(np.max(abs(model-z["beam"][:12])))
    report = dict(seed=policy.seed, ids=ids.tolist(), results=results, posterior_max_error=posterior_error,
                  scenario_endpoint_max_error=scenario_error, wmmse_endpoint_max_error=control_error,
                  raw_to_issued=True, batched_widths="route splits 5,6,13,8,10; full 12-window WMMSE; 4-window blend")
    save_npz(folder/"raw-batch-replay.npz", ids=ids, **outputs)
    write_json(folder/"raw-batch-replay.json", report)
    print("first original group", report, flush=True)
    if any(x["exact_physical_decisions"] != 12 for x in results.values()):
        raise ValueError("Raw batch replay differs; see per-stage maxima")


def run(seed, audit_only=False):
    torch.set_num_threads(2)
    routes = load_routes("dev")
    lookup = {(r.map_id, r.route_id): r for r in routes}
    folder = OUT/"beam-blend"/f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    gold = {}
    for method in METHODS:
        with np.load(ARCHIVE/f"seed-{seed}"/f"{method}.npz") as z:
            keys = np.column_stack([z[k] for k in ("map_id", "route", "frame")])
            gold[method] = z["beam"], z["wsr"], keys
    t = perf_counter()
    policy = BlendPolicy(seed)
    torch.cuda.synchronize()
    setup = perf_counter()-t
    if audit_only:
        audit(policy, routes[0], gold, folder)
        return

    def deliver(r, f, mode):
        torch.cuda.synchronize()
        t = perf_counter()
        beam = policy(history(r.h, f, 24)[None], r.weights[None], r.noise_w, mode)[0]
        torch.cuda.synchronize()
        return beam, 1000*(perf_counter()-t), policy.last_stage_ms.copy()

    cold_mode = METHODS[seed%2]
    _, cold, _ = deliver(routes[0], 26, cold_mode)
    cold_wall = perf_counter()-START
    warm = {method: deliver(routes[0], 27+i, method)[1] for i, method in enumerate(METHODS)}
    hw, others = hardware(), python_cpu_times()
    psutil.cpu_percent()
    measurements = {method: [] for method in METHODS}
    for i, map_id in enumerate(MAPS):
        route_id = i%2
        r, f = lookup[(map_id, route_id)], 44
        for method in METHODS[::1 if (i+seed)%2 == 0 else -1]:
            w, ms, stages = deliver(r, f, method)
            actual = score_physical(r.h[f:f+1], w[None], r.weights, r.noise_w)[1][0]
            measurements[method].append(((map_id, route_id, f), w, ms, actual, stages))
            print("full blend", seed, method, map_id, route_id, round(ms), flush=True)
    cpu, finished = psutil.cpu_percent(), python_cpu_times()
    other_cpu = [v-others.get(k, v) for k, v in finished.items()]
    report = dict(seed=seed, protocol=PROTOCOL_ID, cold_model_setup_s=setup, cold_method=cold_mode,
                  cold_first_ms=cold, process_start_to_first_beam_s=cold_wall, warmup_ms=warm,
                  hardware_before=hw, hardware_after=hardware(), mean_system_cpu_percent=cpu,
                  other_active_python=sum(d>.25 for d in other_cpu), other_python_cpu_s=sum(max(0,d) for d in other_cpu),
                  source_sha256=file_digest(Path(__file__)), stages=["model endpoint", "fused posterior", "WMMSE endpoint", "composition and polish"],
                  scope="Each branch independently starts from fresh physical K24 history; no cross-request beam or posterior cache.",
                  sample="Sorted development maps; alternating routes 0/1, f44; branch order counterbalanced by map and seed.", methods={})
    for method in METHODS:
        ids, beams, times, scores, stages = (np.array(v) for v in zip(*measurements[method], strict=True))
        old, ref, keys = gold[method]
        ix = {tuple(row): i for i, row in enumerate(keys)}
        index = [ix[tuple(key)] for key in ids]
        report["methods"][method] = dict(**percentiles(times), stage_medians_ms=np.median(stages, axis=0).tolist(),
                  archive_sha256=file_digest(ARCHIVE/f"seed-{seed}"/f"{method}.npz"),
                  comparison=comparison(beams, old[index], scores, ref[index]),
                  max_tx_power_error_w=float(np.max(abs((abs(beams)**2).sum(-1)-TX_POWER))))
        save_npz(folder/f"{method}-timing.npz", ids=ids, beam=beams, latency_ms=times, wsr=scores,
                 archived_wsr=ref[index], stage_ms=stages)
    write_json(folder/"timing.json", report)
    print("complete", seed, report["methods"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    run(args.seed, args.audit_only)
