"""Retrace the registered 12 ms development diagnostic in memory (--full-panel for 512 frames)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import FRAME_SECONDS, ROOT, TX_POWER, data_path, file_digest, panel
from scripts.audit_one_frame_aging import BEAMS
from scripts.generate_studio_corpus import CARRIER_HZ, CHUNK_FRAMES, STUDIO_REVISION, random_buildings
from scripts.generate_studio_route import DEFAULT_STUDIO


MAP, ROUTE = 2000, 0
FRAMES = np.arange(32, 32 + CHUNK_FRAMES)
CASES = (("reference", 60000, 2718), ("repeat", 60000, 2718), ("new_seed", 60000, 2719),
         ("fourfold", 240000, 2718), ("fourfold_new_seed", 240000, 2719))
AGE_MS = (0, 0.5, 1, 2, 4, 8, 12)


def trace_time_block(scene, tx, rx, velocity, options, period, samples):
    from backend.solver import _TxSpec, _trace_batched

    specs = [_TxSpec(p.tolist(), None, 10 * np.log10(TX_POWER * 1000), f"tx-{j}")
             for j, p in enumerate(tx)]
    positions = rx.reshape(-1, 3)
    speeds = np.broadcast_to(velocity, rx.shape).reshape(-1, 3)
    paths = _trace_batched(scene, specs, positions.tolist(), speeds.tolist(), 2, options)
    if (list(scene.transmitters) != [f"tx_b_{i}" for i in range(8)]
            or list(scene.receivers) != [f"rx_b_{i}" for i in range(len(positions))]):
        raise RuntimeError("Unexpected Studio transmitter/receiver order")
    response = paths.cfr(frequencies=np.array([0.], np.float32), normalize=False,
                         normalize_delays=False, sampling_frequency=1 / period,
                         num_time_steps=samples, out_type="numpy")
    if response.shape != (len(positions), 1, 8, 4, samples, 1):
        raise RuntimeError(f"Unexpected CFR dimensions: {response.shape}")
    return response[:, 0, :, :, :, 0].reshape(len(rx), 8, 8, 4, samples)


def trace_block(scene, tx, rx, velocity, options):
    h = trace_time_block(scene, tx, rx, velocity, options, FRAME_SECONDS, 2)
    return h[..., 0].copy(), h[..., 1].copy()


def initialize(studio):
    rev = subprocess.check_output(["git", "-C", str(studio), "rev-parse", "HEAD"], text=True).strip()
    if rev != STUDIO_REVISION:
        raise ValueError(f"Studio revision differs: {rev}")
    sys.path.insert(0, str(studio))
    from backend.runtime_env import configure_drjit_llvm_path
    configure_drjit_llvm_path()
    import mitsuba as mi
    mi.set_variant("cuda_ad_mono_polarized")
    from backend.solver_runtime import solver_runtime
    return rev, solver_runtime()


def build_trace_scene(objects):
    from backend.scene_build import build_scene
    from backend.solver import _set_planar_array
    scene = build_scene(objects, CARRIER_HZ / 1e9)
    _set_planar_array(scene, "tx", [4, 1], "iso", "V")
    _set_planar_array(scene, "rx", [1, 1], "iso", "V")
    return scene


def audit(studio):
    rev, runtime = initialize(studio)
    from backend.models import SolverOptions
    dev = panel("dev")
    index = next(i for i, row in enumerate(dev.entries) if row[:2] == (MAP, ROUTE))
    archive = data_path(ROOT / dev.entries[index][2])
    if file_digest(archive) != dev.channel_hashes[index]:
        raise ValueError("Registered development route hash mismatch")
    _, objects, _, geometry_hash = random_buildings(MAP)
    with np.load(archive, allow_pickle=False) as row:
        if (str(row["geometry_sha256"]) != geometry_hash or geometry_hash != dev.geometry_hashes[index]
                or str(row["studio_revision"]) != rev or float(row["carrier_hz"]) != CARRIER_HZ):
            raise ValueError("Reconstructed scene differs from the registered route")
        tx, rx, velocity = row["tx"], row["rx"][FRAMES], row["velocity"]
        registered, weights, noise = row["h"][FRAMES], row["weights"], float(row["noise_w"])
        np.testing.assert_allclose(np.diff(row["time"][FRAMES]), FRAME_SECONDS)
    with np.load(BEAMS, allow_pickle=False) as row:
        mask = (row["map"] == MAP) & (row["route"] == ROUTE) & (row["k"] == 1)
        ix = np.flatnonzero(mask & np.isin(row["target_frame"], FRAMES[1:]))
        ix = ix[np.argsort(row["target_frame"][ix])]
        np.testing.assert_array_equal(row["source_frame"][ix], FRAMES[:-1])
        np.testing.assert_array_equal(row["target_frame"][ix], FRAMES[1:])
        beams = row["beams"][ix]
        archived_scores = row["wsr"][ix]
    def scores(h):
        return score_physical(h, beams, weights, noise)[1]
    old, moved = scores(registered[:-1]), scores(registered[1:])
    np.testing.assert_allclose(moved, archived_scores, rtol=1e-8, atol=1e-8)
    reference_h = None
    tests = {}
    for name, rays, seed in CASES:
        scene = build_trace_scene(objects)
        opts = SolverOptions(txPattern="iso", rxPattern="iso", pathSamplesPerSource=rays, pathSeed=seed)
        h, doppler = trace_block(scene, tx, rx, velocity, opts)
        source, target, evolved = scores(h[:-1]), scores(h[1:]), scores(doppler[:-1])
        if reference_h is None:
            reference_h = h
        tests[name] = dict(samples_per_source=rays, seed=seed, source=float(source.mean()),
                           moved=float(target.mean()), doppler=float(evolved.mean()),
                           source_minus_moved_per_pair=(source - target).tolist(),
                           source_minus_doppler_per_pair=(source - evolved).tolist(),
                           max_abs_cfr_difference_from_first_retrace=float(np.max(np.abs(h - reference_h))),
                           max_abs_wsr_difference_same_coordinates_vs_archive=float(np.max(np.abs(source - old))))
        print(f"{name}: source={source.mean():.4f} moved={target.mean():.4f} "
              f"doppler={evolved.mean():.4f}", flush=True)
    return dict(panel=dev.id, map=MAP, route=ROUTE, frames=FRAMES.tolist(), target_frames=FRAMES[1:].tolist(),
                frame_seconds=FRAME_SECONDS, raw_channel_sha256=dev.channel_hashes[index],
                geometry_sha256=geometry_hash, beam_sha256=file_digest(BEAMS), studio_revision=rev,
                runtime=runtime, definition="Same archived 7 beams optimized on H[f-1] in every row; "
                "true WSR on the source coordinates, moved coordinates or source paths evolved by Doppler for 12 ms. "
                "Mean in bit/s/Hz. All 64 links, four ports, ideal delivery, 1e-4 W/Tx. "
                "First whole eight-frame ray-tracing batch of the diagnostic, one previously reconstructed dev route.",
                registered=dict(source=float(old.mean()), moved=float(moved.mean()),
                                source_minus_moved_per_pair=(old - moved).tolist()), retraces=tests)


def audit_panel(studio, *, age_sweep=False):
    revision, runtime = initialize(studio)
    from backend.models import SolverOptions

    opts = SolverOptions(txPattern="iso", rxPattern="iso", pathSamplesPerSource=60000, pathSeed=2718)
    dev = panel("dev")
    targets = np.arange(32, 64)
    first_block = (targets[0] - 1) // CHUNK_FRAMES * CHUNK_FRAMES
    sources = targets - 1
    all_rows, input_hashes, geometries = {}, {}, {}
    errors = []
    with np.load(BEAMS, allow_pickle=False) as beam_archive:
        archived = {key: beam_archive[key] for key in
                    ("map", "route", "k", "target_frame", "source_frame", "beams", "wsr")}
    for (m, r, relative), expected_hash, expected_geometry in zip(
            dev.entries, dev.channel_hashes, dev.geometry_hashes, strict=True):
        archive = data_path(ROOT / relative)
        if file_digest(archive) != expected_hash:
            raise ValueError(f"Registered channel hash mismatch: {relative}")
        _, objects, _, geo = random_buildings(m)
        with np.load(archive, allow_pickle=False) as raw:
            if (str(raw["geometry_sha256"]) != geo or geo != expected_geometry
                    or str(raw["studio_revision"]) != revision or float(raw["carrier_hz"]) != CARRIER_HZ):
                raise ValueError(f"Geometry or tracing configuration mismatch: {relative}")
            tx, rx, v = raw["tx"], raw["rx"], raw["velocity"]
            h, weights, noise = raw["h"], raw["weights"], float(raw["noise_w"])
            np.testing.assert_allclose(np.diff(raw["time"]), FRAME_SECONDS)
        input_hashes[relative], geometries[m] = expected_hash, geo
        np.testing.assert_allclose(rx[targets] - rx[sources], np.broadcast_to(v, rx[targets].shape) * FRAME_SECONDS,
                                   rtol=0, atol=1e-9)
        beams = []
        for k in (0, 1):
            ix = np.flatnonzero((archived["map"] == m) & (archived["route"] == r) & (archived["k"] == k))
            ix = ix[np.argsort(archived["target_frame"][ix])]
            np.testing.assert_array_equal(archived["target_frame"][ix], targets)
            np.testing.assert_array_equal(archived["source_frame"][ix], targets - k)
            w = archived["beams"][ix]
            np.testing.assert_allclose(score_physical(h[targets], w, weights, noise)[1],
                                       archived["wsr"][ix], rtol=1e-8, atol=1e-8)
            beams.append(w)
        instant, old = beams
        scene = build_trace_scene(objects)
        positions, evolved = [], []
        aged_blocks = []
        for start in range(first_block, targets[-1] + 1, CHUNK_FRAMES):
            coords = rx[start:start + CHUNK_FRAMES]
            if age_sweep:
                step_ms = 0.5
                sample_index = np.asarray([int(age / step_ms) for age in AGE_MS])
                history = trace_time_block(scene, tx, coords, v, opts, step_ms * 1e-3, int(sample_index[-1]) + 1)
                selected = np.take(history, sample_index, axis=-1)
                aged_blocks.append(selected)
                block, doppler = selected[..., 0], selected[..., -1]
            else:
                block, doppler = trace_block(scene, tx, coords, v, opts)
            positions.append(block)
            evolved.append(doppler)
        positions, evolved = np.concatenate(positions), np.concatenate(evolved)
        prev_retrace, next_retrace = positions[sources - first_block], positions[targets - first_block]
        next_doppler = evolved[sources - first_block]
        rows = {}
        for key, channel, w in (("archive_source", h[sources], old), ("archive_target", h[targets], old),
                                ("archive_instant", h[targets], instant), ("retrace_source", prev_retrace, old),
                                ("retrace_target", next_retrace, old), ("retrace_instant", next_retrace, instant),
                                ("doppler_target", next_doppler, old)):
            rows[key] = score_physical(channel, w, weights, noise)[1]
        rows["retrace_loss"] = rows["retrace_source"] - rows["retrace_target"]
        rows["doppler_loss"] = rows["retrace_source"] - rows["doppler_target"]
        if age_sweep:
            aged = np.concatenate(aged_blocks)[sources - first_block]
            for age_index, age in enumerate(AGE_MS):
                rows[f"{age:g}ms"] = score_physical(aged[..., age_index], old, weights, noise)[1]
        errors.append(np.abs(rows["retrace_source"] - rows["archive_source"]))
        all_rows[(m, r)] = rows
        print(f"map {m} route {r}: geometry loss {rows['retrace_loss'].mean():.3f}, "
              f"Doppler loss {rows['doppler_loss'].mean():.3f}", flush=True)
        del scene

    def aggregate(mask):
        maps = {}
        for m in sorted(geometries):
            routes = [rows for (map_id, _), rows in all_rows.items() if m == map_id]
            maps[m] = {key: float(np.mean([row[key][mask].mean() for row in routes])) for key in routes[0]}
        means = {key: float(np.mean([row[key] for row in maps.values()])) for key in next(iter(maps.values()))}
        return dict(frames=len(all_rows) * int(np.sum(mask)), mean_wsr_bit_s_hz=means, per_map=maps)

    error = np.concatenate(errors)
    if age_sweep:
        table = aggregate(np.ones(len(targets), dtype=bool))
        previous = json.loads((ROOT / "results/horizon/rt-one-step-panel.json").read_bytes())
        endpoints = previous["all"]["mean_wsr_bit_s_hz"]
        keys = [f"{age:g}ms" for age in AGE_MS]
        means = table["mean_wsr_bit_s_hz"]
        return dict(panel=dev.id, maps=len(geometries), routes=len(all_rows), frames=table["frames"],
                    source_frames=[int(sources[0]), int(sources[-1])], sample_offsets_ms=list(AGE_MS),
                    mean_wsr_bit_s_hz={k: means[k] for k in keys},
                    per_map={m: {k: data[k] for k in keys} for m, data in table["per_map"].items()},
                    comparison_to_prior_run=dict(
                        source_0ms_delta=means[keys[0]] - endpoints["retrace_source"],
                        doppler_12ms_delta=means[keys[-1]] - endpoints["doppler_target"],
                        retraced_target_12ms=means["retrace_target"]),
                    definition="512 common source snapshots, each with its own archived source-CSI WMMSE "
                    "beam. Evaluate the same beam at each offset using only source-path Doppler evolution. "
                    "Rates are in bit/s/Hz; average frames per route, then routes per map, then maps. "
                    "Ideal instantaneous availability of source CSI. Offsets do not simulate NR signaling.",
                    samples_per_source=60000, path_seed=2718, geometry_sha256=geometries,
                    raw_channel_sha256=input_hashes, beam_sha256=file_digest(BEAMS), studio_revision=revision,
                    runtime=runtime)
    return dict(panel=dev.id, maps=len(geometries), routes=len(all_rows), source_block_first=int(first_block),
                target_first=int(targets[0]), target_last=int(targets[-1]), frame_seconds=FRAME_SECONDS,
                samples_per_source=60000, path_seed=2718, geometry_sha256=geometries,
                raw_channel_sha256=input_hashes, beam_sha256=file_digest(BEAMS), studio_revision=revision,
                runtime=runtime, definition="All source and target columns use the same archived source-frame "
                "synchronous noiseless WMMSE beam. Instant columns evaluate the archived target-frame beam. "
                "Doppler uses per-path phase evolution for 12 ms with source geometry held fixed. "
                "Recomputed geometry uses the original eight-frame ray-tracing batches. Routes then maps equally weighted.",
                same_source_wsr_absolute_retrace_error=dict(median=float(np.median(error)),
                                                           p95=float(np.percentile(error, 95)), max=float(error.max())),
                all=aggregate(np.ones(len(targets), dtype=bool)), boundary=aggregate(targets % CHUNK_FRAMES == 0),
                within_block=aggregate(targets % CHUNK_FRAMES != 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--full-panel", action="store_true")
    scope.add_argument("--age-sweep", action="store_true", help="Check full-panel fixed-beam WSR at sub-frame intervals")
    parser.add_argument("--studio", type=Path, default=DEFAULT_STUDIO)
    args = parser.parse_args()
    if args.full_panel or args.age_sweep:
        result = audit_panel(args.studio.resolve(), age_sweep=args.age_sweep)
    else:
        result = audit(args.studio.resolve())
    if args.write_results:
        name = "rt-one-step-panel.json" if args.full_panel else "rt-one-step-convergence.json"
        if args.age_sweep:
            name = "doppler-age-slots.json"
        target = ROOT / "results/horizon" / name
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(target)
