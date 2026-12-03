"""Development-only fixed-latest-frame intervention on trained variable-history models."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from .audit import reference_beams
from .data import PROTOCOL_ID, load_routes
from .statistics import paired_maps


OUT = ROOT / "results/history-v1/temporal-order"
ARMS = ("normal", "reverse_older", "repeat_latest")
FIXED_AR = ("reverse_older_fixed_forecast", "repeat_latest_fixed_forecast")


def change_history(x, operation):
    import torch
    if operation == "reverse_older":
        return torch.cat((x[:, :-1].flip([1]), x[:, -1:]), dim=1)
    if operation == "repeat_latest":
        return x[:, -1:].expand_as(x)
    if operation == "normal":
        return x
    raise ValueError(f"Unexpected operation {operation!r}")


def unit_gram(h):
    h = np.asarray(h, dtype=np.complex128)
    power = (np.abs(h)**2).sum(axis=-1)
    return h[..., :, None].conj() * h[..., None, :] / np.maximum(power[..., None, None], 1e-30)


def masked_error(p, q, mask):
    return np.where(mask, (np.abs(p - q)**2).sum(axis=(-1, -2)), 0.).sum(axis=(1, 2))


def interference_db(gram, gain, w, noise):
    fraction = np.einsum("fjk,frjkq,fjq->frj", w.conj(), gram, w).real
    cross = np.where(np.eye(8,dtype=bool),0.,gain * np.maximum(fraction,0.))
    return 10 * np.log10(noise + cross.sum(axis=-1))


def hold_gram_reference(routes):
    count = 0
    error = 0.
    for route in routes:
        send, latest = route.h[route.frames], route.h[route.frames-1]
        mask = np.any(send != 0, axis=-1) & ~np.eye(8, dtype=bool)
        error += masked_error(unit_gram(send), unit_gram(latest), mask).sum()
        count += int(mask.sum())
    return dict(nonzero_target_cross_links=count, latest_to_target=float(error / count))


def summarize_seeds(family):
    """Write paired equal-map results once the registered three seeds are available."""
    files = [family / f"seed-{s}" / "summary.json" for s in (0, 1, 2)]
    if not all(path.is_file() for path in files):
        return
    rows = [json.loads(path.read_bytes()) for path in files]
    if any(row["protocol_id"] != PROTOCOL_ID or row["seed"] != s or row["frames"] != 624
           or row["K"] != rows[0]["K"] for s, row in enumerate(rows)):
        raise ValueError("Seed checkpoint summaries belong to different panels")
    arms = tuple(rows[0]["results"])
    if any(set(row["results"]) != set(arms) for row in rows):
        raise ValueError("Run the same temporal interventions for all three checkpoints")
    scores = {arm: [row["results"][arm] for row in rows] for arm in arms}
    means = {}
    for arm, values in scores.items():
        metrics = ("wsr", "head_to_target", "head_to_latest", "true_gain_head_shape_interference_db_mae",
                   "true_gain_latest_shape_interference_db_mae")
        means[arm] = {key: float(np.mean([v[key] for v in values]))
                      for key in metrics if all(key in v for v in values)}
        means[arm]["by_seed_wsr"] = [v["wsr"] for v in values]
        means[arm]["map_wsr"] = {m: float(np.mean([v["map_wsr"][m] for v in values]))
                                for m in values[0]["map_wsr"]}
    paired = {arm: paired_maps([v["map_wsr"] for v in scores["normal"]], means[arm]["map_wsr"])
              for arm in arms if arm != "normal"}
    result = dict(protocol_id=PROTOCOL_ID, K=rows[0]["K"], seeds=[0, 1, 2], results=means,
                  paired_normal_minus=paired, reference=rows[0]["reference"],
                  interventions=rows[0]["interventions"])
    if set(FIXED_AR).issubset(arms):
        result["paired_fixed_minus_recomputed_forecast"] = {
            arm: paired_maps([v["map_wsr"] for v in scores[arm + "_fixed_forecast"]], means[arm]["map_wsr"])
            for arm in ARMS[1:]}
    (family / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(checkpoint, routes, hold_forecast=False):
    import torch
    from .forecast_encoding import ForecastEncoding
    from .replay import load_checkpoint
    from .train import batch_data

    model, stored = load_checkpoint(checkpoint)
    k = model.config.k
    if k < 4:
        raise ValueError("The fixed-latest order ablation requires at least two distinct older frames")
    if hold_forecast and (not isinstance(model.tokenizer, ForecastEncoding) or k >= 24):
        raise ValueError("Forecast control requires an appended AR slot before the internal tokenizer")
    arms = ARMS + FIXED_AR if hold_forecast else ARMS
    keys = []
    arrays = {arm: {"wsr": [], "beam": [], "gram_target_sse": [], "gram_latest_sse": [],
                    "head_interference_db_abs_error": []} for arm in arms}
    old_beams = reference_beams()
    old_interference_db_abs_error = []
    counts = []
    baseline_sse = []
    checked_frames = 0
    fixed_checks = {arm: 0 for arm in FIXED_AR} if hold_forecast else {}
    with torch.inference_mode():
        for ri, route in enumerate(routes):
            for frames in np.array_split(route.frames, (len(route.frames) + 15)//16):
                examples = [(ri, f) for f in frames]
                h, weights, noise, _ = batch_data(routes, examples, k)
                # The independent scorer below always reads the original send-frame truth.
                send, latest = route.h[frames], route.h[frames-1]
                target_g, latest_g = unit_gram(send), unit_gram(latest)
                gain = (abs(send.astype(np.complex128))**2).sum(-1)
                held = np.stack([old_beams[route.map_id,route.route_id,f-1] for f in frames])
                true_db = interference_db(target_g,gain,held,route.noise_w)
                old_db = interference_db(latest_g,gain,held,route.noise_w)
                old_interference_db_abs_error.extend(np.abs(old_db-true_db).mean(-1))
                mask = np.any(send != 0, axis=-1) & ~np.eye(8, dtype=bool)
                counts.extend(mask.sum(axis=(1, 2)))
                baseline_sse.extend(masked_error(latest_g, target_g, mask))
                keys.extend((route.map_id, route.route_id, f) for f in frames)
                original_augmented = None

                def save_augmented(_module, args):
                    nonlocal original_augmented
                    original_augmented = args[0].clone()
                    if original_augmented.shape[1] != k + 1:
                        raise AssertionError("Missing AR forecast slot")

                def keep_ar_change_raw(_module, args):
                    # Intervene only after computing AR on the original, correctly ordered window.
                    # Slot K-1 is the newest observation and slot K is the forecast.
                    packed = args[0]
                    torch.testing.assert_close(packed, original_augmented, atol=0., rtol=0.)
                    raw = change_history(packed[:, :k], arm.removesuffix("_fixed_forecast"))
                    changed = torch.cat((raw, packed[:, k:]), dim=1)
                    torch.testing.assert_close(changed[:, -2:], original_augmented[:, -2:], atol=0., rtol=0.)
                    fixed_checks[arm] += len(frames)
                    return (changed, *args[1:])

                for arm in arms:
                    x = h if arm in FIXED_AR else change_history(h, arm)
                    torch.testing.assert_close(x[:, -1], h[:, -1], atol=0., rtol=0.)
                    if arm == "normal":
                        # Independently check every complex value at the actual tokenizer input,
                        # including the pair permutation used by the trained decoder.
                        original = h.cpu().numpy()
                        w_np = weights.cpu().numpy()
                        idx = np.arange(8)
                        diag = original[:, -1, idx, idx, :]
                        order = np.asarray([np.lexsort((idx, -(abs(d)**2).sum(-1), -w))
                                            for d, w in zip(diag, w_np, strict=True)])
                        expected = np.stack([row[:, o][:, :, o] for row, o in zip(original, order, strict=True)])
                        def check_tokenizer(_module, args):
                            nonlocal checked_frames
                            np.testing.assert_array_equal(args[0].cpu().numpy(), expected)
                            checked_frames += len(expected)
                    with ExitStack() as hooks:
                        if arm == "normal":
                            hooks.enter_context(model.tokenizer.register_forward_pre_hook(check_tokenizer))
                            if hold_forecast:
                                hooks.enter_context(model.tokenizer.tokenizer.register_forward_pre_hook(save_augmented))
                        elif arm in FIXED_AR:
                            hooks.enter_context(model.tokenizer.tokenizer.register_forward_pre_hook(keep_ar_change_raw))
                        w, gram = model(x, weights, noise, return_gram=True)
                    beam = w.cpu().numpy()
                    gram = gram.cpu().numpy().astype(np.complex128)
                    if not np.isfinite(gram).all():
                        raise ValueError("Nonfinite structured-head Gram")
                    np.testing.assert_allclose(gram, gram.conj().swapaxes(-1, -2), atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(np.trace(gram, axis1=-2, axis2=-1), 1, atol=1e-5, rtol=1e-6)
                    arrays[arm]["wsr"].extend(score_physical(send, beam, route.weights, route.noise_w)[1])
                    arrays[arm]["beam"].extend(beam)
                    arrays[arm]["gram_target_sse"].extend(masked_error(gram, target_g, mask))
                    arrays[arm]["gram_latest_sse"].extend(masked_error(gram, latest_g, mask))
                    head_db = interference_db(gram,gain,held,route.noise_w)
                    arrays[arm]["head_interference_db_abs_error"].extend(np.abs(head_db-true_db).mean(-1))
    keys, counts = np.asarray(keys), np.asarray(counts)
    if checked_frames != len(keys) or any(n != len(keys) for n in fixed_checks.values()):
        raise AssertionError("Incomplete tokenizer inspection of the original trajectories")
    results = {}
    for arm, values in arrays.items():
        for key in values:
            values[key] = np.asarray(values[key])
        by_map = {}
        for m in sorted(set(keys[:, 0])):
            route_means = [values["wsr"][(keys[:, 0] == m) & (keys[:, 1] == r.route_id)].mean()
                           for r in routes if r.map_id == m]
            by_map[str(m)] = float(np.mean(route_means))
        results[arm] = dict(wsr=float(np.mean(list(by_map.values()))), map_wsr=by_map,
                            head_to_target=float(values["gram_target_sse"].sum()/counts.sum()),
                            head_to_latest=float(values["gram_latest_sse"].sum()/counts.sum()),
                            true_gain_head_shape_interference_db_mae=float(values["head_interference_db_abs_error"].mean()),
                            true_gain_latest_shape_interference_db_mae=float(np.mean(old_interference_db_abs_error)))
    archive = checkpoint.parent/"frames.npz"
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(np.column_stack([saved[n] for n in ("map_id", "route", "send_frame")]), keys)
        diff = float(np.max(abs(saved["wsr"] - arrays["normal"]["wsr"])))
    if diff > .01:
        raise AssertionError(f"Normal inference differs from saved per-frame WSR, max {diff:g}")
    for arm in arms[1:]:
        results[arm]["paired_normal_minus_arm"] = {
            m: v-results[arm]["map_wsr"][m] for m,v in results["normal"]["map_wsr"].items()}
    out = OUT / checkpoint.parent.parent.name / checkpoint.parent.name
    out.mkdir(parents=True, exist_ok=True)
    raw = dict(map_id=keys[:, 0], route=keys[:, 1], send_frame=keys[:, 2], target_link_count=counts,
               latest_target_sse=np.asarray(baseline_sse), latest_interference_db_abs_error=old_interference_db_abs_error)
    for arm, values in arrays.items():
        raw.update({arm + "_" + key: value for key, value in values.items()})
    np.savez_compressed(out / "frames.npz", **raw)
    report = dict(protocol_id=PROTOCOL_ID, checkpoint_sha256=file_digest(checkpoint), K=k,
                  seed=stored["seed"],
                  frames=len(keys), results=results, reference=hold_gram_reference(routes),
                  tokenizer_permutation_checked=True, tokenizer_checked_frames=checked_frames,
                  fixed_forecast_checked_frames=fixed_checks,
                  normal_archive_max_abs_wsr_difference=diff,
                  masks="Head-to-target, head-to-latest and latest-to-target share the same mask: every nonzero "
                        "cross-link target H[f]. Errors use equal-link squared Frobenius distance. A zero latest channel "
                        "has zero Gram. All masks and truth are unchanged across arms.",
                  interference_probe="Offline, use the true H[f] link energy, fixed H[f-1] WMMSE beam, and either "
                                     "learned or previous unit-trace Gram to estimate I+noise. Report absolute dB "
                                     "error averaged over all receivers and frames. Zero prior Gram estimates zero power.",
                  interventions="reverse_older reverses H[f-K:f-1] while keeping H[f-1] latest. repeat_latest "
                                "fills all K slots with H[f-1]. These out-of-distribution inference interventions "
                                "use the same trained checkpoint and solver. For an AR tokenizer they recompute "
                                "the forecast unless suffixed _fixed_forecast. In those arms the original AR "
                                "prediction and H[f-1] are held bitwise fixed at the numeric tokenizer input.")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(checkpoint.parent, {a: results[a]["wsr"] for a in arms}, report["reference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--hold-forecast", action="store_true", help="Also intervene after computing AR on the intact window")
    args = parser.parse_args()
    dev = load_routes("dev")
    if args.checkpoints:
        for checkpoint in args.checkpoints:
            run(checkpoint, dev, hold_forecast=args.hold_forecast)
        for family in {path.parent.parent.name for path in args.checkpoints}:
            summarize_seeds(OUT / family)
    else:
        print(hold_gram_reference(dev))
