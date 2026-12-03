"""Compare learned cross-link scales and physical posterior SNR in the same 4x4 solve."""
import argparse
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.compare_dev import aggregate
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from .audit import reference_beams
from .baseline_predictor import forecasts
from .data import PROTOCOL_ID, history, load_routes
from .order_ablation import interference_db, masked_error, unit_gram
from .statistics import paired_maps


def projection_error(routes, ids, q, k):
    """Match the order-ablation metrics and mask, with no changes to solver inputs."""
    wmmse = reference_beams()
    count = 0
    observations = []
    for route in routes:
        select = (ids[:, 0] == route.map_id) & (ids[:, 1] == route.route_id)
        frames = ids[select, 2]
        np.testing.assert_array_equal(frames, route.frames)
        held = np.stack([wmmse[route.map_id, route.route_id, f-1] for f in frames])
        truth = route.h[frames].astype(np.complex128)
        windows = np.stack([history(route.h, f, k) for f in frames])
        ar = forecasts(windows, k // 2, .001).astype(windows.dtype)
        ref = unit_gram(truth)
        mask = np.any(truth != 0, axis=-1) & ~np.eye(8, dtype=bool)
        count += int(mask.sum())
        gain = (abs(truth)**2).sum(-1)
        actual_db = interference_db(ref, gain, held, route.noise_w)
        estimates = dict(previous=unit_gram(windows[:, -1]), tokenizer_ar=unit_gram(ar),
                         frozen_wmmse_posterior=q[select])
        values = {}
        for name, estimate in estimates.items():
            predicted_db = interference_db(estimate, gain, held, route.noise_w)
            values[name] = (masked_error(estimate, ref, mask).sum(), np.abs(predicted_db - actual_db).mean())
        observations.append(values)
    return {name: dict(unit_gram_mse=float(sum(row[name][0] for row in observations)/count),
                       true_gain_interference_db_mae=float(np.mean([row[name][1] for row in observations])))
            for name in observations[0]}


def solve(matrix, direction, scales, prices, regularizer):
    """Solve A_j = lambda_j I + sum_{r != j} price_r scale_rj Q_rj at fixed power per Tx."""
    strength = prices[:, :, None] * scales * (~np.eye(8, dtype=bool))
    system = (strength[..., None, None] * matrix).sum(1) + regularizer[..., None, None] * np.eye(4)
    beam = np.linalg.solve(system, direction[..., None])[..., 0]
    norm = np.linalg.norm(beam, axis=-1, keepdims=True)
    fallback = np.zeros_like(beam)
    fallback[..., 0] = 1.
    return np.sqrt(TX_POWER) * np.where(norm > 0, beam / np.maximum(norm, 1e-100), fallback)


def evaluate(checkpoint, routes):
    trained = json.loads((checkpoint.parent / "metrics.json").read_bytes())
    kh = trained["model"]["k"]
    folder = ROOT / "results/history-v1/baseline" / f"k{kh}"
    posterior_path = folder / "dev-posterior.npz"
    registration = json.loads((folder / "summary.json").read_bytes())
    digest = file_digest(posterior_path)
    if digest != registration["posterior_sha256"] or registration["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Baseline posterior differs from its registration")
    with np.load(posterior_path, allow_pickle=False) as file:
        targets = np.column_stack([file[n] for n in ("map_id", "route", "frame")])
        mean, cov, noise = file["mean"], file["covariance"], file["noise_w"]
    readout_path = checkpoint.parent / "solver-readouts.npz"
    with np.load(readout_path, allow_pickle=False) as read:
        keys = np.column_stack([read[n] for n in ("map_id", "route", "frame")])
        if not file_digest(checkpoint) == str(read["checkpoint_sha256"]) == trained["checkpoint_sha256"]:
            raise ValueError("Readouts and checkpoint disagree")
        index = {tuple(key): i for i, key in enumerate(keys)}
        idx = [index[tuple(key)] for key in targets]
        if len(index) != 624 or len(targets) != 624 or len(set(idx)) != 624:
            raise ValueError("Incomplete development panel")
        learned_scales = read["scales"][idx]
        prices, reg, learned_d = read["prices"][idx], read["lambdas"][idx], read["direction"][idx]
    post_g = mean[..., :, None].conj() * mean[..., None, :] + cov
    trace = np.maximum(np.trace(post_g, axis1=-2, axis2=-1).real, 0.)
    denominator = trace[..., None, None]
    q = np.divide(post_g, denominator, out=np.zeros_like(post_g), where=denominator > 0)
    snr = TX_POWER * trace / noise.reshape(-1, 1, 1)
    pair = np.arange(8)
    direct = mean[:, pair, pair].conj()
    by_route = {(r.map_id, r.route_id): r for r in routes}
    arms = {}
    for name, d, alpha, lam in (
            ("learned", learned_d, prices, reg),
            ("fixed", direct, np.ones_like(prices), np.ones_like(reg))):
        for source, scales in (("learned_trace", learned_scales), ("physical_trace", snr)):
            beam = solve(q, d, scales, alpha, lam)
            values = {}
            for (m, r), route in by_route.items():
                select = (targets[:, 0] == m) & (targets[:, 1] == r)
                f = targets[select, 2]
                np.testing.assert_array_equal(f, route.frames)
                np.testing.assert_allclose(noise[select], route.noise_w)
                values[m, r] = score_physical(route.h[f], beam[select], route.weights, route.noise_w)[1].mean()
            scores = aggregate(values)
            arms[f"{name}_{source}"] = dict(wsr=scores["mean_wsr_bit_s_hz"], map_wsr=scores["map_wsr"])
    cross = np.broadcast_to(~np.eye(8, dtype=bool), snr.shape)
    percentiles = [0, 50, 90, 99, 100]
    return dict(protocol_id=PROTOCOL_ID, seed=trained["seed"], K=kh, dev_frames=len(targets),
                checkpoint_sha256=trained["checkpoint_sha256"], readout_sha256=file_digest(readout_path),
                posterior_sha256=digest, arms=arms,
                shape_errors=projection_error(routes, targets, q, kh),
                shape_definition="Same mask and offline probe as order_ablation. Unit Gram squared "
                                 "Frobenius errors average all nonzero target cross-links. Interference "
                                 "errors use true gains and fixed previous-snapshot WMMSE beams. Local "
                                 "AR(K/2), ridge .001, is the deterministic forecast in the AR tokenizer.",
                learned_scale_quantiles_0_50_90_99_100=np.percentile(learned_scales[cross], percentiles).tolist(),
                physical_scale_quantiles_0_50_90_99_100=np.percentile(snr[cross], percentiles).tolist(),
                description="Q = (mu^H mu + covariance)/trace from the same-K frozen causal posterior. "
                            "Zero trace yields the zero matrix. Solve A_j d_out = d_j and normalize the output "
                            "to 1e-4 W per Tx. Every comparison uses the identical Q and target frames. "
                            "Learned group keeps the trained direction vector d, positive receiver prices "
                            "and Tx regularizers. Fixed group uses conjugated posterior direct-link mean, "
                            "unit receiver prices and unit Tx regularizers (zero direction falls back to port 0). "
                            "Within each group replace only the learned dimensionless scalar s with "
                            "P_tx * trace(E[h^Hh]) / receiver noise_w. This deterministic policy uses "
                            "one linear solve and no iterative WMMSE optimization.")


def summarize_seeds(family):
    files = [family / f"seed-{s}" / "physical-readout.json" for s in (0, 1, 2)]
    if not all(path.is_file() for path in files):
        return
    rows = [json.loads(path.read_bytes()) for path in files]
    first = rows[0]
    if any(row["seed"] != i or row["protocol_id"] != PROTOCOL_ID
           or row["posterior_sha256"] != first["posterior_sha256"] for i, row in enumerate(rows)):
        raise ValueError("Physical readout comparison requires the same frozen posterior for every seed")
    means = {}
    for arm in first["arms"]:
        values = [row["arms"][arm] for row in rows]
        means[arm] = dict(wsr=float(np.mean([v["wsr"] for v in values])),
                          seed_wsr=[v["wsr"] for v in values],
                          map_wsr={m: float(np.mean([v["map_wsr"][m] for v in values]))
                                   for m in values[0]["map_wsr"]})
    paired = {}
    for group in ("learned", "fixed"):
        physical = [row["arms"][group+"_physical_trace"]["map_wsr"] for row in rows]
        paired[group] = paired_maps(physical, means[group+"_learned_trace"]["map_wsr"])
    result = dict(protocol_id=PROTOCOL_ID, K=first["K"], seeds=[0,1,2], arms=means,
                  posterior_sha256=first["posterior_sha256"], description=first["description"],
                  shape_errors=first["shape_errors"], paired_physical_minus_learned_trace=paired)
    (family / "physical-readout.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    dev = load_routes("dev")
    for path in args.checkpoints:
        result = evaluate(path, dev)
        destination = path.parent / "physical-readout.json"
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print({key: round(row["wsr"], 4) for key, row in result["arms"].items()}, flush=True)
    for family in {path.parent.parent for path in args.checkpoints}:
        summarize_seeds(family)
