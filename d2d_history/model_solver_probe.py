"""Development interventions on the learned Gram direction and direct-link readout.

All variants keep the checkpoint's prices, cross-link scales and regularizers.
Future inputs are allowed only in this post-hoc diagnostic and labeled accordingly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from d2d_beamforming.compare_dev import aggregate
from d2d_beamforming.metrics import score_physical
from d2d_inkling.solver import _finalize_beams, _hermitian_solve
from .data import PROTOCOL_ID, load_routes
from .replay import load_checkpoint
from .train import batch_data, write_json


@torch.inference_mode()
def probe(checkpoint, routes):
    # Create ordinary parameter tensors, as in deployment and the main dev replay.
    with torch.inference_mode(False):
        model, stored = load_checkpoint(checkpoint)
    rows = {}
    cache = {}
    readouts = {name: [] for name in ("map_id", "route", "frame", "scales", "prices", "lambdas", "direction")}

    def capture(_, _args, out):
        cache["diagnostics"] = out[1]

    def capture_direction(_, _args, raw):
        cache["d"] = torch.complex(raw[..., :4], raw[..., 4:])

    hook = model.head.register_forward_hook(capture)
    direction_hook = model.head.direction_head.register_forward_hook(capture_direction)
    eye = torch.eye(4, device="cuda", dtype=torch.complex64)
    try:
        for ri, route in enumerate(routes):
            route_values = {}
            for frames in np.array_split(route.frames, 3):
                h, weights, noise, target = batch_data(routes, [(ri, f) for f in frames], model.config.k)
                w = model(h, weights, noise)
                slots = torch.arange(8, device=h.device)
                strength = h[:, -1, slots, slots].abs().square().sum(-1)
                order = strength.argsort(descending=True, stable=True)
                order = order.gather(1, weights.gather(1, order).argsort(descending=True, stable=True))
                ix = torch.arange(len(frames), device=h.device)[:, None, None]
                inverse = order.argsort()
                canonical = (ix, order[:, :, None], order[:, None, :])
                physical = (ix, inverse[:, :, None], inverse[:, None, :])
                port_order = inverse.unsqueeze(-1).expand(-1, -1, 4)
                last = h[:, -1][canonical]
                future = target[canonical]
                diag = cache["diagnostics"]
                learned_d = cache["d"]
                readouts["map_id"].extend([route.map_id] * len(frames))
                readouts["route"].extend([route.route_id] * len(frames))
                readouts["frame"].extend(frames)
                readouts["scales"].extend(diag["scales"][physical].cpu().numpy())
                readouts["prices"].extend(diag["price"].gather(1, inverse).cpu().numpy())
                readouts["lambdas"].extend(diag["lambdas"].gather(1, inverse).cpu().numpy())
                readouts["direction"].extend(learned_d.gather(1, port_order).cpu().numpy())
                base = score_physical(route.h[frames], w.cpu().numpy(), route.weights, route.noise_w)[1]
                route_values.setdefault("model", []).extend(base)
                for g_source, channel in (("learned", None), ("previous", last), ("offline_current", future)):
                    if channel is None:
                        # Preserve the actual scale-sensitive float32 assembly in the original head.
                        system = diag["A"]
                    else:
                        unit = channel / torch.linalg.vector_norm(channel, dim=-1, keepdim=True).clamp_min(1e-30)
                        gram = unit.conj().unsqueeze(-1) * unit.unsqueeze(-2)
                        scaled = diag["scales"][..., None, None] * gram
                        system = torch.einsum("br,brjkp->bjkp", diag["price"].to(scaled.dtype), scaled)
                        system += diag["lambdas"][..., None, None] * eye
                    for d_source, d in (("learned", learned_d), ("previous", last[:, slots, slots].conj()),
                                        ("offline_current", future[:, slots, slots].conj())):
                        # The solution is invariant to the direct-field norm when nonzero.
                        # For exactly zero direct links retain the model's learned direction.
                        d = torch.where(torch.linalg.vector_norm(d, dim=-1, keepdim=True) > 0, d, learned_d)
                        u, _, _ = _hermitian_solve(system, d, model.head.lambda_min)
                        v, _ = _finalize_beams(u, d)
                        v = v.gather(1, port_order)
                        scores = score_physical(route.h[frames], v.cpu().numpy(), route.weights, route.noise_w)[1]
                        if g_source == d_source == "learned":
                            np.testing.assert_array_equal(scores, base)
                        route_values.setdefault(f"gram_{g_source}_d_{d_source}", []).extend(scores)
            for arm, scores in route_values.items():
                rows.setdefault(arm, {})[(route.map_id, route.route_id)] = float(np.mean(scores))
    finally:
        hook.remove()
        direction_hook.remove()
    results = {}
    for arm, values in rows.items():
        score = aggregate(values)
        results[arm] = dict(wsr=score["mean_wsr_bit_s_hz"], map_wsr=score["map_wsr"])
    np.testing.assert_allclose(results["model"]["wsr"], stored["wsr"], rtol=1e-6, atol=1e-5)
    np.savez_compressed(checkpoint.parent / "solver-readouts.npz", checkpoint_sha256=stored["checkpoint_sha256"],
                        **{key: np.asarray(value) for key, value in readouts.items()})
    return dict(protocol=PROTOCOL_ID, seed=stored["seed"], K=model.config.k,
                replay_minus_archive=results["model"]["wsr"] - stored["wsr"],
                frames=sum(len(r.frames) for r in routes), checkpoint_sha256=stored["checkpoint_sha256"],
                note="Development interventions keep receiver prices, learned scales and Tx regularizers. "
                     "Rank-one substitutions replace unit-trace shape. An absent cross-link has zero Gram. "
                     "Absent direct links retain the learned direction.",
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    routes = load_routes("dev")
    for checkpoint in args.checkpoints:
        result = probe(checkpoint, routes)
        write_json(checkpoint.parent / "solver-probe.json", result)
        print({arm: round(row["wsr"], 4) for arm, row in result["results"].items()}, flush=True)
    for family in {checkpoint.parent.parent for checkpoint in args.checkpoints}:
        files = [family / f"seed-{s}" / "solver-probe.json" for s in (0, 1, 2)]
        if not all(p.is_file() for p in files):
            continue
        seeds = [json.loads(p.read_bytes()) for p in files]
        if any(row["seed"] != s or row["frames"] != 624 or row["K"] != seeds[0]["K"]
               or row["protocol"] != PROTOCOL_ID for s, row in enumerate(seeds)):
            raise ValueError("Probe seed summaries disagree with the panel")
        means = {}
        for arm in seeds[0]["results"]:
            values = [row["results"][arm] for row in seeds]
            means[arm] = dict(wsr=float(np.mean([v["wsr"] for v in values])),
                              seed_wsr=[v["wsr"] for v in values],
                              map_wsr={m: float(np.mean([v["map_wsr"][m] for v in values]))
                                       for m in values[0]["map_wsr"]})
        write_json(family / "solver-probe.json", dict(protocol=PROTOCOL_ID, K=seeds[0]["K"],
                   frames=624, seeds=[0, 1, 2], results=means, note=seeds[0]["note"]))


if __name__=="__main__":
    main()
