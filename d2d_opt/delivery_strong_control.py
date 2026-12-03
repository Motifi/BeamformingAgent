"""Measure the locked K24 CPU control from each raw development history to its beam."""
import argparse
import ctypes
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import struct
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import psutil
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import batch, save_npz, write_json
from d2d_history.data import load_routes
from .confirmation import summarize
from .confirmation_engine import Control
from .confirmation_spec import read


OUT = ROOT / "results/optimization-v2/delivery/strong-control"
LOCK = ROOT / "results/optimization-v2/confirmation/lock.json"


def logical_cores():
    """Read Windows logical CPU indices, physical core IDs and efficiency classes."""
    get_sets = ctypes.windll.kernel32.GetSystemCpuSetInformation
    length = ctypes.c_ulong(0)
    get_sets(None, 0, ctypes.byref(length), None, 0)
    buf = ctypes.create_string_buffer(length.value)
    if not get_sets(buf, length.value, ctypes.byref(length), None, 0):
        raise ctypes.WinError()
    offset, cores = 0, []
    while offset < length.value:
        size, kind = struct.unpack_from("<II", buf, offset)
        if kind == 0:
            _, group, logical, physical, _, _, efficiency = struct.unpack_from("<IHBBBBB", buf, offset + 8)
            if group != 0:
                raise ValueError("Specify an implementation for this processor group")
            cores.append(dict(logical=logical, core=physical, efficiency=efficiency))
        offset += size
    return cores


def pin(cpu):
    cores = logical_cores()
    before = psutil.cpu_percent(interval=2, percpu=True)
    process = psutil.Process()
    allowed = process.cpu_affinity()
    candidates = [c for c in cores if c["logical"] in allowed]
    high = max(c["efficiency"] for c in candidates)
    def load(c):
        siblings = [n["logical"] for n in cores if n["core"] == c["core"]]
        return sum(before[i] for i in siblings), before[c["logical"]], c["logical"]
    if cpu is None:
        cpu = min((c for c in candidates if c["efficiency"] == high), key=load)["logical"]
    if cpu not in allowed:
        raise ValueError(f"Unavailable logical processor {cpu}")
    process.cpu_affinity([cpu])
    if process.cpu_affinity() != [cpu]:
        raise RuntimeError("Affinity did not bind")
    return dict(logical_cpu=cpu, previous_affinity=allowed, physical_topology=cores,
                preceding_two_second_cpu_percent=before, priority=int(process.nice()))


def blas_libraries():
    libraries = {}
    for m in psutil.Process().memory_maps():
        if "openblas" not in Path(m.path).name.lower():
            continue
        dll = ctypes.CDLL(m.path)
        for symbol in ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads", "openblas_get_num_threads"):
            if hasattr(dll, symbol):
                libraries[Path(m.path).name] = int(getattr(dll, symbol)())
                break
        else:
            raise RuntimeError(f"Cannot verify thread count for {m.path}")
    if not libraries or set(libraries.values()) != {1}:
        raise RuntimeError(f"BLAS thread check failed {libraries}")
    return libraries


def python_jobs():
    result = []
    for p in psutil.process_iter(["name", "pid", "ppid"]):
        if (p.info["name"] or "").lower() != "python.exe":
            continue
        try:
            args = p.cmdline()
            module = (args[args.index("-m") + 1] if "-m" in args else "python")
            times = p.cpu_times()
            result.append(dict(pid=p.pid, parent=p.ppid(), module=module, cpu_seconds=times.user+times.system,
                               affinity=p.cpu_affinity()))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def host_sample():
    return dict(utc=datetime.now(timezone.utc).isoformat(), monotonic=time.perf_counter(),
                logical_cpu_percent=psutil.cpu_percent(interval=None, percpu=True), python_jobs=python_jobs())


def infer(solver, route, frame):
    tic = time.perf_counter_ns()
    x = batch(route, 24, [frame])
    weights = np.broadcast_to(route.weights, (1, 8)).copy()
    beam = solver(x, weights, route.noise_w)[0]
    return beam, (time.perf_counter_ns() - tic) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, help="Logical CPU. Default selects the least busy performance core.")
    args = parser.parse_args()
    freeze = file_digest(LOCK)
    lock = read(LOCK)
    spec = lock["spec"]
    ctrl = spec["control"]
    if (ctrl["k"], ctrl["solver"], ctrl["steps"]) != (24, "empirical", 64):
        raise ValueError("Wrong confirmation lock")
    ref = spec["dev_reference"]["control"]
    registered = ROOT / ref["path"]
    sources = {name: digest for name,digest in lock["inputs"]["files"].items()
               if name.startswith(("d2d_history/", "d2d_beamforming/", "protocol/")) or
               name in ("d2d_opt/confirmation.py", "d2d_opt/confirmation_engine.py",
                        "d2d_opt/predict_doppler.py", "d2d_opt/predict_risk.py", "d2d_opt/portfolio.py",
                        ctrl["residual_table"], ref["path"]) or name.startswith(ctrl["posterior_folder"] + "/")}
    for name, digest in sources.items():
        if file_digest(ROOT / name) != digest:
            raise ValueError(f"Locked source changed {name}")
    routes = load_routes("dev")
    n_frames = sum(len(r.frames) for r in routes)
    if n_frames != 624:
        raise ValueError("Expected 624 registered development frames")
    solver = Control(ctrl)
    affinity = pin(args.cpu)
    threads = blas_libraries()
    warm = [infer(solver, routes[0], frame)[1] for frame in routes[0].frames[:3]]
    # Take low-frequency occupancy samples between routes, outside every timing interval.
    psutil.cpu_percent(interval=None, percpu=True)
    samples = [host_sample()]
    elapsed, beams = [], []
    for r in routes:
        for f in r.frames:
            beam, ms = infer(solver, r, f)
            elapsed.append(ms)
            beams.append(beam)
        samples.append(host_sample())
        print(f"Completed {len(beams)}/{n_frames}, latest {ms:.1f} ms", flush=True)
    beams = np.stack(beams)
    data, scores = summarize(routes, beams)
    power = (abs(beams)**2).sum(axis=-1)
    np.testing.assert_allclose(power, TX_POWER, atol=1e-10, rtol=3e-5)
    with np.load(registered, allow_pickle=False) as z:
        for key in ("map_id", "route", "frame"):
            np.testing.assert_array_equal(z[key], data[key])
        frame_delta = abs(z["wsr"] - data["wsr"])
        def projector(b):
            return b[..., :,None] * b[...,None,:].conj() / TX_POWER
        projector_diff = float(abs(projector(beams) - projector(z["beam"])).max())
    if file_digest(LOCK) != freeze or file_digest(registered) != ref["sha256"]:
        raise ValueError("The lock or development reference changed")
    elapsed = np.asarray(elapsed)
    count = int(np.count_nonzero(elapsed <= 12.0))
    net = scores["updated"]["mean_wsr_bit_s_hz"] - ref["mean_wsr"]
    check = dict(max_abs_frame_wsr_delta=float(frame_delta.max()), mean_abs_frame_wsr_delta=float(frame_delta.mean()),
                 mean_wsr_delta=float(net), registered_mean=ref["mean_wsr"], maximum_projector_delta=projector_diff,
                 max_abs_power_error_w=float(abs(power-TX_POWER).max()), min_power_w=float(power.min()),
                 max_power_w=float(power.max()), frames_identical=True)
    OUT.mkdir(parents=True, exist_ok=True)
    artifact = OUT / "frames.npz"
    save_npz(artifact, **data, cpu_elapsed_ms=elapsed, tx_power_w=power, protocol_id=spec["protocol"])
    latency = dict(zip(("p50_ms", "p95_ms", "p99_ms"), np.percentile(elapsed, [50,95,99]).tolist()))
    latency.update(mean_ms=float(elapsed.mean()), min_ms=float(elapsed.min()), max_ms=float(elapsed.max()),
                   count_within_12_ms=count, fraction_within_12_ms=count/n_frames)
    report = dict(protocol=spec["protocol"], split="dev", ctrl=ctrl, cpu=platform.processor(),
                  platform=platform.platform(), python=sys.version, numpy=np.__version__, control_name=spec["control_name"],
                  lock_sha256=freeze, locked_input_hashes=sources, code_sha256=file_digest(Path(__file__)),
                  frames_sha256=file_digest(artifact), reference=ref, archive_check=check, frames=n_frames,
                  affinity=affinity, blas_threads=threads, warmup_first_three_excluded_ms=warm, scores=scores,
                  batch_size=1, timing=latency, host_load_samples=samples, batch1_wall_clock="perf_counter_ns",
                  process_pid=os.getpid(), reproduction=f".research/rt-env/Scripts/python.exe -m d2d_opt.delivery_strong_control --cpu {affinity['logical_cpu']}",
                  timing_boundary="Start immediately before copying H[f-24:f] and system weights. Stop after the locked CPU Control returns W[8,4]. Every frame runs causal prediction, its own 320-step Gaussian WMMSE warm start and 64-step empirical WMMSE. Raw development routes, calibration and sample indices are resident. Truth scoring is outside all timers.",
                  contention="Pinned benchmark only. Other processes retained their OS affinity. Host occupancy is interval-averaged between routes and includes the benchmark. The first sample has no meaningful occupancy interval. CPU seconds for concurrent Python jobs are cumulative.")
    write_json(OUT / "summary.json", report)
    print(latency, check, flush=True)
    if abs(net) > .0005 or frame_delta.max() > .02:
        raise ValueError("Batch-one measurements exceed the locked development replay tolerances")


if __name__ == "__main__":
    main()
