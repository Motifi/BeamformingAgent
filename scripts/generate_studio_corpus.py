"""Generate new random-building maps from the recovered mobile D2D experiment design.

From the project root: python -m scripts.generate_studio_corpus --start 31000 --maps 2 --routes 2 --frames 64
Each route is independent of the other maps requested in the same invocation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from d2d_beamforming.simulation import FRAME_SECONDS, REGISTRATION, TX_POWER, dataset_root, panel
from scripts.generate_studio_route import DEFAULT_STUDIO, NOISE_W, pilot_data, save_new


STUDIO_REVISION = "81886a21427d7355b5c1fd3c792d92a3320204e1"
HISTORICAL_BLOB = "a44491bb1c561cfa37649b818e6e4c1eecaa88cc"
CARRIER_HZ = 3.5e9
CHUNK_FRAMES = 8


def random_buildings(map_id):
    from backend.models import BuildingFootprint
    from shapely.geometry import Polygon

    rng = np.random.default_rng(map_id)
    records = []
    for index in range(rng.integers(8, 17)):
        center = rng.uniform(-32, 32, 2)
        extent = rng.uniform([2, 1], [7, 5])
        angle = rng.uniform(-1.3, 1.3)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * extent @ rotation.T + center
        records.append(dict(id=f"building-{index}", category="building", height=rng.uniform(4, 16),
                            material=rng.choice(["itu_concrete", "itu_brick", "itu_glass"]),
                            enuPoints=[dict(x=x, y=y, z=0) for x, y in corners]))
    objects = [BuildingFootprint.model_validate(item) for item in records]
    occupied = [Polygon([(p.x, p.y) for p in obj.enuPoints]).buffer(0.35) for obj in objects]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return records, objects, occupied, digest


def layout(map_id, route, occupied, times):
    from shapely.geometry import LineString, Point

    rng = np.random.default_rng([map_id, route, 831])
    tx, rx, velocity = [], [], []
    for _ in range(8):
        for _ in range(5000):
            origin = rng.uniform(-18, 18, 2)
            angle = rng.uniform(-np.pi, np.pi)
            start = origin + rng.uniform(4, 21) * np.array([np.cos(angle), np.sin(angle)])
            heading = rng.uniform(-np.pi, np.pi)
            speed = rng.uniform(0.7, 4.0) * np.array([np.cos(heading), np.sin(heading)])
            path = start + times[:, None] * speed
            if any(g.intersects(Point(origin)) or g.intersects(LineString(path)) for g in occupied):
                continue
            if all(np.linalg.norm(origin - p[:2]) >= 1 for p in tx):
                break
        else:
            raise ValueError(f"Could not place eight collision-free links for map {map_id}, route {route}")
        tx.append(np.r_[origin, rng.uniform(1.5, 2.3)])
        rx.append(np.column_stack((path, np.full(len(times), rng.uniform(1.2, 1.6)))))
        velocity.append(np.r_[speed, 0.0])
    return np.asarray(tx), np.stack(rx, axis=1), np.asarray(velocity)


def trace(scene, objects, tx, rx, velocity, options):
    from backend.scene_build import foliage_crowns
    from backend.solver import _TxSpec, _trace_batched, to_numpy

    n = len(rx)
    h = np.empty((n, 8, 8, 4), np.complex64)
    los = np.empty((n, 8, 8), bool)
    counts = np.empty((n, 8, 8), np.int64)
    specs = [_TxSpec(p.tolist(), None, 10 * np.log10(TX_POWER * 1e3), f"tx-{i}") for i, p in enumerate(tx)]
    for first in range(0, n, CHUNK_FRAMES):
        block = slice(first, min(first + CHUNK_FRAMES, n))
        positions = rx[block].reshape(-1, 3)
        speeds = np.broadcast_to(velocity, rx[block].shape).reshape(-1, 3)
        rays = _trace_batched(scene, specs, positions.tolist(), speeds.tolist(), 2, options,
                              crowns=foliage_crowns(objects))
        if (list(scene.transmitters) != [f"tx_b_{i}" for i in range(8)]
                or list(scene.receivers) != [f"rx_b_{i}" for i in range(len(positions))]):
            raise RuntimeError("Studio changed the requested device order")
        cfr = rays.cfr(frequencies=np.array([0.], np.float32), normalize_delays=False,
                       normalize=False, out_type="numpy")
        if cfr.shape != (len(positions), 1, 8, 4, 1, 1):
            raise RuntimeError(f"Unexpected native CFR axes: {cfr.shape}")
        h[block] = cfr[:, 0, :, :, 0, 0].reshape(-1, 8, 8, 4)
        valid = to_numpy(rays.valid).astype(bool)
        lengths = to_numpy(rays.tau) * 299792458
        direct = np.linalg.norm(positions[:, None] - tx, axis=-1)
        los[block] = (valid & (np.abs(lengths - direct[..., None]) < 0.003)).any(-1).reshape(-1, 8, 8)
        counts[block] = valid.sum(-1).reshape(-1, 8, 8)
    if not np.isfinite(h).all() or not np.any(h):
        raise ValueError("Non-finite or entirely empty route channel")
    return h, los, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=31000, help="First new map ID")
    parser.add_argument("--maps", type=int, default=1)
    parser.add_argument("--routes", type=int, default=1, help="Number of routes to generate per map")
    parser.add_argument("--first-route", type=int, default=0, help="First route ID within each selected map")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--studio", type=Path, default=DEFAULT_STUDIO)
    parser.add_argument("--variant", choices=("cuda_ad_mono_polarized", "llvm_ad_mono_polarized"),
                        default="cuda_ad_mono_polarized")
    args = parser.parse_args()
    if min(args.start, args.first_route) < 0 or min(args.maps, args.routes) < 1 or args.frames < 2:
        parser.error("Expected nonnegative starting IDs, positive map and route counts, and at least two frames")
    out = args.out_dir if args.out_dir is not None else dataset_root() / "generated" / "random-buildings"
    maps = range(args.start, args.start + args.maps)
    routes = range(args.first_route, args.first_route + args.routes)
    registered = {m for name in REGISTRATION["panels"] for m, _, _ in panel(name).entries}
    for m in maps:
        if m in registered:
            parser.error(f"Map {m} belongs to a registered split")
        for r in routes:
            target = out / f"map-{m}-route-{r}.npz"
            if target.exists():
                parser.error(f"Archive already exists: {target}")
    studio = args.studio.resolve()
    revision = subprocess.check_output(["git", "-C", str(studio), "rev-parse", "HEAD"], text=True).strip()
    if revision != STUDIO_REVISION:
        parser.error(f"Expected Studio revision {STUDIO_REVISION}, found {revision}")
    sys.path.insert(0, str(studio))
    from backend.runtime_env import configure_drjit_llvm_path
    configure_drjit_llvm_path()
    import mitsuba as mi
    mi.set_variant(args.variant)
    from backend.models import SolverOptions
    from backend.scene_build import build_scene
    from backend.solver import _set_planar_array
    from backend.solver_runtime import solver_runtime

    times = np.arange(args.frames) * FRAME_SECONDS
    opts = SolverOptions(txPattern="iso", rxPattern="iso", pathSamplesPerSource=60000, pathSeed=2718)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    runtime = solver_runtime()
    for m in maps:
        records, objects, occupied, digest = random_buildings(m)
        scene = build_scene(objects, CARRIER_HZ / 1e9)
        _set_planar_array(scene, "tx", [4, 1], "iso", "V")
        _set_planar_array(scene, "rx", [1, 1], "iso", "V")
        for r in routes:
            tx, rx, v = layout(m, r, occupied, times)
            h, los, counts = trace(scene, objects, tx, rx, v, opts)
            meta = dict(schema_version=1, experiment="unregistered_random_buildings", buildings=records,
                        geometry_seed=m, layout_seed=[m, r, 831], pilot_seed=[m, r, 301],
                        historical_source_git_blob=HISTORICAL_BLOB, generator_sha256=source_hash,
                        runtime=runtime, studio_revision=revision, solver_options=opts.model_dump(mode="json"),
                        max_depth=2, chunk_frames=CHUNK_FRAMES, tx_array=[4, 1], rx_array=[1, 1],
                        element_spacing_wavelengths=0.5, frequency_offset_hz=0, normalize_delays=False,
                        normalize_channel=False, axes=["time", "rx", "tx", "tx_port"], position_frame="ENU_m",
                        frame_seconds=FRAME_SECONDS, decision_lead_frames=1, power_w_per_tx=TX_POWER,
                        bandwidth_hz=1e6, temperature_k=290., noise_figure_db=7.,
                        pilot_variance_log10_range=[-10.4, -8.2], pilot_error="independent proper complex Gaussian",
                        feedback="s % period == 0 and s + delay <= f - 1", period_range=[1, 3], delay_range=[1, 6])
            arrays = dict(h=h, tx=tx, rx=rx, velocity=v, time=times, los=los, paths=counts,
                          map_id=m, route=r, geometry_sha256=digest, noise_w=NOISE_W, power_w=TX_POWER,
                          studio_revision=revision, carrier_hz=CARRIER_HZ, boresight_enu=[1, 0, 0],
                          axes=meta["axes"], mitsuba_variant=mi.variant(), metadata_json=json.dumps(meta))
            target = out / f"map-{m}-route-{r}.npz"
            save_new(target, {**arrays, **pilot_data(h, seed=301, map_id=m, route=r)})
            print(f"{target} | {args.frames} frames | H{h.shape} | geometry {digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
