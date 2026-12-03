"""Generate one unregistered mobile D2D route with the local Sionna RT Studio.

Default: 64 synchronous snapshots of eight D2D pairs passing a concrete corner.
For a custom route, pass --project (a saved Studio project or static CSI request)
and --trajectory (JSON with time[T] in seconds and rx[T,8,3] in ENU metres).
Optional tx[8,3] or tx[T,8,3] overrides the project's ordered Tx positions.
Indices r=j identify communicating pairs; device order is preserved.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from d2d_beamforming.simulation import FRAME_SECONDS as DT, TX_POWER as POWER_W, dataset_root

DEFAULT_STUDIO = ROOT.parent / "Sionna-RT-Studio"
NOISE_W = 1.380649e-23 * 290. * 1e6 * 10**.7
LEGACY_SOURCE = "a44491bb1c561cfa37649b818e6e4c1eecaa88cc"


def enu(xyz):
    return dict(zip(("x", "y", "z"), map(float, xyz), strict=True))


def demo(frames):
    if frames < 2:
        raise ValueError("A mobile route needs at least two frames")
    time = DT * np.arange(frames)
    tx = np.array([[0., 4. * j, 1.5] for j in range(8)])
    start = tx + [12., -1.08, 0.]
    velocities = np.array([[0., 2. - 0.12 * j, 0.] for j in range(8)])
    rx = start + time[:, None, None] * velocities
    block = dict(id="street-corner", category="building", material="itu_concrete",
                 height=5., enuPoints=[enu(p) for p in [(6, 0, 0), (7, 0, 0), (7, 3, 0), (6, 3, 0)]])
    txs = [dict(id=f"tx-{j}", enu=enu(p), height=p[2], heightReference="enu",
                antennaArraySize=[4, 1], beamsteeringAzimuth=90.) for j, p in enumerate(tx)]
    rxs = [dict(id=f"rx-{r}", enu=enu(p), height=p[2], heightReference="enu",
                antennaArraySize=[1, 1]) for r, p in enumerate(start)]
    request = dict(txs=txs, rxs=rxs, buildings=[block], maxDepth=2,
                   options=dict(los=True, specularReflection=True, txPattern="iso", rxPattern="iso",
                                txPolarization="V", rxPolarization="V", pathSamplesPerSource=60000))
    return request, time, rx, None


def trajectory(document):
    time, rx = np.asarray(document["time"], float), np.asarray(document["rx"], float)
    if (time.ndim != 1 or len(time) < 2 or
            not np.allclose(time, DT * np.arange(len(time)), rtol=0, atol=1e-9)):
        raise ValueError("time must start at 0 and advance by 0.012 seconds")
    if rx.shape != (len(time), 8, 3) or not np.isfinite(rx).all():
        raise ValueError("rx must contain 8 finite ENU positions per frame")
    tx = None if "tx" not in document else np.asarray(document["tx"], float)
    if tx is not None and (tx.shape not in ((8, 3), rx.shape) or not np.isfinite(tx).all()):
        raise ValueError("tx must have shape [8,3] or [T,8,3] in ENU metres")
    return time, rx, tx


def pilot_data(h, seed, map_id, route):
    """Replay the original route RNG, including the order of the two Gaussian blocks."""
    rng = np.random.default_rng([map_id, route, seed])
    variance = 10. ** rng.uniform(-10.4, -8.2, size=(8, 8))
    delay = rng.integers(1, 7, size=(8, 8))
    period = rng.integers(1, 4, size=(8, 8))
    weights = rng.uniform(.7, 1.3, 8).astype(np.float32)
    z = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
    error = z * np.sqrt(variance[None, :, :, None] / 2)
    return dict(period=period, delay=delay, weights=weights, pilot_variance=variance,
                pilot_obs=(h + error).astype(np.complex64))


def moved(devices, positions):
    return [dict(device, enu=enu(p), height=float(p[2]), heightReference="enu")
            for device, p in zip(devices, positions, strict=True)]


def trace(request, rx, tx, rt_seed):
    from backend.csi_runs import CsiRunRequest, solve_csi_run
    if len(request["txs"]) != 8 or len(request["rxs"]) != 8:
        raise ValueError("A D2D scene requires eight ordered transmitters and eight ordered receivers")
    req = dict(request, mode="static", output="cir_cfr", freqGhz=3.5, numSubcarriers=1,
               systemBandwidthMhz=1., noiseFigureDb=7., normalizeDelays=False,
               options=dict(request.get("options", {}), pathSeed=rt_seed))
    req["txs"] = [dict(d, powerDbm=float(10 * np.log10(POWER_W * 1000))) for d in req["txs"]]
    base = CsiRunRequest.model_validate(req)
    for devices, polarization, count in ((base.txs, base.options.txPolarization, 4),
                                          (base.rxs, base.options.rxPolarization, 1)):
        if polarization not in ("V", "H") or any(np.prod(d.antennaArraySize) != count for d in devices):
            raise ValueError("Use four single-polarization Tx elements and one single-polarization Rx element")
    base = base.model_dump(mode="json")
    h = np.empty((len(rx), 8, 8, 4), np.complex64)
    los = np.empty(h.shape[:3], bool)
    paths = np.empty(h.shape[:3], np.int32)
    actual_tx = np.empty(rx.shape, np.float64)
    for f, rx_pos in enumerate(rx):
        data = dict(base, rxs=moved(base["rxs"], rx_pos))
        if tx is not None:
            data["txs"] = moved(base["txs"], tx if tx.ndim == 2 else tx[f])
        run = solve_csi_run(CsiRunRequest.model_validate(data))
        try:
            with np.load(Path(run.directory.name) / "csi.npz", allow_pickle=False) as a:
                raw = a["h_freq"]
                if (raw.shape != (1, 8, 1, 8, 4, 1) or not np.isfinite(raw).all()
                        or a["frequencies"].tolist() != [0.] or bool(a["normalize_delays"])):
                    raise ValueError("Unexpected Studio CFR axes, normalization or frequency offset")
                h[f] = raw[0, :, 0, :, :, 0]
                valid = a["valid_paths"][0]
                tau = a["tau_geometric"][0]
                paths[f] = np.count_nonzero(valid, axis=-1)
                actual_tx[f] = a["tx_positions"]
                np.testing.assert_allclose(a["rx_positions"][0], rx_pos, rtol=0, atol=1e-7)
                distance = np.linalg.norm(rx_pos[:, None] - actual_tx[f], axis=-1)
                los[f] = np.any(valid & (np.abs(tau * 299792458. - distance[..., None]) < .003), axis=-1)
                reconstructed = (a["a"][0, :, 0, :, :, :] * valid[:, :, None, :]).sum(axis=-1)
                np.testing.assert_allclose(h[f], reconstructed, rtol=2e-5, atol=1e-8)
            scene_id = run.summary["sceneId"]
        finally:
            run.directory.cleanup()
    return h, los, paths, actual_tx, base, scene_id


def channel_quality(h):
    """Keep real coverage holes and stationary frames while surfacing their counts."""
    if not np.isfinite(h).all() or not np.any(h):
        raise ValueError("Cannot publish an all-zero or nonfinite channel trajectory")
    distinct = len({hashlib.sha256(frame.tobytes()).digest() for frame in h})
    return dict(duplicate_frames=len(h) - distinct,
                zero_link_frames=int(np.sum(~np.any(h != 0, axis=-1))),
                zero_frames=int(np.sum(~np.any(h != 0, axis=(1, 2, 3)))))


def save_new(target, arrays):
    """Publish the complete NPZ without replacing an existing archive."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        staging = Path(stream.name)
    try:
        with staging.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        if os.name == "nt":
            os.rename(staging, target)  # Windows rejects an existing target.
        else:
            os.link(staging, target)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", type=Path, default=DEFAULT_STUDIO)
    parser.add_argument("--out-dir", type=Path, default=dataset_root() / "generated")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--frames", type=int, help="demo length (default 64); custom routes use their JSON timestamps")
    parser.add_argument("--map-id", type=int, default=30001)
    parser.add_argument("--route", type=int, default=0)
    parser.add_argument("--seed", type=int, default=301, help="Final component of the pilot, clock and weight RNG seed [map, route, seed]")
    parser.add_argument("--rt-seed", type=int, default=2718, help="Independent RT path tracing seed")
    parser.add_argument("--variant", choices=("cuda_ad_mono_polarized", "llvm_ad_mono_polarized"),
                        default="cuda_ad_mono_polarized")
    args = parser.parse_args()
    if bool(args.project) != bool(args.trajectory) or (args.project and args.frames is not None):
        parser.error("Pass --project and --trajectory together; --frames only sets the demo length")
    if min(args.map_id, args.route, args.seed, args.rt_seed) < 0 or args.rt_seed > 2**31 - 1:
        parser.error("Expected nonnegative IDs and seeds, with the RT seed at most 2^31-1")
    splits = json.loads((ROOT / "protocol/splits.json").read_bytes())
    if any(args.map_id == entry["map"] for entries in splits.values() for entry in entries):
        parser.error("Choose a map ID outside the registered train, dev and holdout maps")
    target = args.out_dir / f"map-{args.map_id}-route-{args.route}.npz"
    if target.exists():
        parser.error(f"Archive already exists: {target}")
    studio = args.studio.resolve()
    if not (studio / "backend/csi_runs.py").is_file():
        parser.error(f"Studio checkout not found at {studio}")
    sys.path.insert(0, str(studio))
    from backend.runtime_env import configure_drjit_llvm_path
    configure_drjit_llvm_path()
    import mitsuba as mi
    mi.set_variant(args.variant)
    from backend.solver_runtime import solver_runtime

    if args.project:
        raw = args.project.read_bytes()
        request = json.loads(raw)
        if request.get("format") == "SionnaRTStudio Project":
            from scripts.research_workflows import read_project
            request = read_project(raw).request
        time, rx, tx = trajectory(json.loads(args.trajectory.read_bytes()))
    else:
        request, time, rx, tx = demo(64 if args.frames is None else args.frames)
    revision = subprocess.check_output(["git", "-C", str(studio), "rev-parse", "HEAD"], text=True).strip()
    h, los, paths, tx, base, scene_id = trace(request, rx, tx, args.rt_seed)
    quality = channel_quality(h)
    geometry = {k: base[k] for k in ("buildings", "materials", "freqGhz")}
    digest = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    velocity = np.diff(rx, axis=0) / np.diff(time)[:, None, None]
    tx_directions = []
    for dev in base["txs"]:
        az, el = np.deg2rad([dev["beamsteeringAzimuth"], dev["beamsteeringElevation"]])
        tx_directions.append([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)])
    meta = dict(schema_version=2, seed=args.seed, map_id=args.map_id, route=args.route,
                pilot_rng_seed=[args.map_id, args.route, args.seed], rt_seed=args.rt_seed,
                legacy_generator_git_blob=LEGACY_SOURCE, channel_quality=quality,
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                studio_revision=revision, runtime=solver_runtime(), scene_id=scene_id, studio_request=base,
                experiment="unregistered_example", frame_seconds=DT, decision_lead_frames=1,
                channel_reference="unprecoded per-port complex baseband, 0 Hz offset, absolute delays",
                snapshots="geometrically retraced synchronous positions, one joint 8x8 solve per time",
                array_spacing_wavelengths=.5, receiver_temperature_k=290.,
                pilot_model="Raw gain-domain iid circular complex AWGN per port; log10 variance U[-10.4,-8.2] per link",
                feedback="period U{1,2,3}, delay U{1,...,6}; use only s % period == 0 and s + delay <= f - 1",
                weights_model="U[0.7,1.3] per receiver, fixed by map, route and pilot RNG seed",
                los_definition="any valid path within 3 mm of the direct geometric distance",
                velocity_reference="velocity[rx,xyz] is initial forward difference; rx_velocity is per-frame",
                project_input_sha256=hashlib.sha256(raw).hexdigest() if args.project else None)
    dirs = np.asarray(tx_directions)
    arrays = dict(h=h, time=time, los=los, paths=paths, rx=rx,
                  tx=tx[0], tx_positions=tx, velocity=velocity[0],
                  rx_velocity=np.concatenate([velocity, velocity[-1:]]),
                  boresight_enu=dirs[0] if np.allclose(dirs, dirs[0]) else dirs,
                  tx_boresight_enu=dirs, carrier_hz=3.5e9, power_w=POWER_W, noise_w=NOISE_W,
                  axes=["time", "rx", "tx", "tx_port"], studio_revision=revision, mitsuba_variant=args.variant,
                  map_id=args.map_id, route=args.route, geometry_sha256=digest, metadata_json=json.dumps(meta))
    arrays.update(pilot_data(h, args.seed, args.map_id, args.route))
    save_new(target, arrays)
    scored_los = np.diagonal(los[25:], axis1=1, axis2=2)
    transitions = int(np.sum(scored_los[1:] != scored_los[:-1]))
    print(f"{target} | {len(time)} frames | H{h.shape} | {transitions} direct LOS transitions in frames 25+")


if __name__ == "__main__":
    main()
