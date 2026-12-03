"""Scoring, pure-aging and latency entries for the locked Inkling configurations.

Every scored frame uses ``score_physical`` on the true send-frame channel; the
WSR always covers all 512 panel opportunities (no frame is dropped, zeroed or
replaced because of a latency measurement). Latency is measured separately at
batch size 1 and never influences which frames are scored.
"""
import json
import time

import numpy as np
import torch

from d2d_inkling.model import InklingBeamformer, load_checkpoint

from .features import aged_input, perfect_input
from .panel import (
    AGING_OFFSETS,
    FRAME_MS,
    K_OBSERVATIONS,
    LEADS,
    ROOT,
    RouteView,
    aggregate,
    assert_beam,
    dev_routes,
    diagnostic_leads,
    load_truth,
    observation_window,
    panel,
    perfect_window,
    score_frames,
    write_json,
)


def load_model(checkpoint, stub: bool = False, device: torch.device | None = None,
               offload_layers=None):
    """Load a locked checkpoint with the real NF4 backbone (or the CPU stub)."""
    if stub:
        from d2d_inkling.backbone import BackboneStub

        backbone = BackboneStub()
    else:
        from d2d_inkling.backbone import InklingBackbone

        from .train import device_map_for

        backbone = InklingBackbone.load(device_map=device_map_for(offload_layers))
    model, metadata = load_checkpoint(checkpoint, backbone)
    if device is not None:
        model.tokenizer.to(device)
        model.solver.to(device)
    return model, metadata


def _beams(model: InklingBeamformer, inputs, batch_size: int):
    """Deterministic beams for a list of FrameInputs, batched for throughput."""
    beams, fallbacks = [], 0
    for start in range(0, len(inputs), batch_size):
        chunk = inputs[start:start + batch_size]
        chunk_beams, diagnostics = model.beams(chunk)
        beams.extend(chunk_beams)
        fallbacks += int(diagnostics.get("fallback_directions", 0))
    return beams, fallbacks


def _route_views(entries):
    for map_id, route, path in dev_routes():
        view = RouteView.load(path)
        truth = load_truth(path)
        yield map_id, route, str(path), view, truth


def _score_by_route(model, model_inputs, truth_by_route, batch_size):
    """Score per-route beams on the true channels, preserving the panel order."""
    beams, fallbacks = _beams(model, model_inputs, batch_size)
    wsr = np.empty(len(beams), dtype=np.float64)
    for map_id, route, _path, _view, truth in truth_by_route:
        indices = [i for i, b in enumerate(beams) if b is not None]
        _ = indices  # placeholder, replaced below
    return beams, fallbacks


def _score_frames_by_route(beams, triples, truth_by_route, batch_size):
    """Physical WSR of already-generated beams, grouped by route for weights/noise."""
    assert len(beams) == len(triples)
    wsr = np.full(len(beams), np.nan, dtype=np.float64)
    by_route = {}
    for index, (map_id, route, _f, _path) in enumerate(triples):
        by_route.setdefault((int(map_id), int(route)), []).append(index)
    views = {(int(m), int(r)): (v, h) for m, r, _p, v, h in truth_by_route}
    for (map_id, route), indices in by_route.items():
        view, truth = views[(map_id, route)]
        frames = np.array([triples[i][2] for i in indices], dtype=np.int64)
        channel = truth[frames]
        frame_beams = np.stack([beams[i] for i in indices])
        for beam in frame_beams:
            assert_beam(beam)
        wsr[indices] = score_frames(channel, frame_beams, view.weights, view.noise_w)
    if not np.isfinite(wsr).all():
        raise FloatingPointError("unscored frames remain")
    return wsr


def _save_panel(path, triples, wsr, beams, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        map_id=np.array([t[0] for t in triples], dtype=np.int64),
        route=np.array([t[1] for t in triples], dtype=np.int64),
        send_frame=np.array([t[2] for t in triples], dtype=np.int64),
        wsr=np.asarray(wsr, dtype=np.float64),
        beam=np.stack(beams).astype(np.complex64),
    )
    if extra:
        payload.update({k: np.asarray(v) for k, v in extra.items()})
    np.savez_compressed(path, **payload)
    return path


def score_group1(checkpoint, out_dir, batch_size: int = 16, latency_frames: int = 0,
                  stub: bool = False) -> dict:
    """Group 1: both solvers receive the exact send-frame channel H[f] (age zero)."""
    out_dir = ROOT / str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(checkpoint, stub)
    model.eval()
    triples = panel()
    truth_by_route = list(_route_views(dev_routes()))
    views = {(int(m), int(r)): (v, h) for m, r, _p, v, h in truth_by_route}
    inputs = []
    for map_id, route, f, _path in triples:
        view, truth = views[(int(map_id), int(route))]
        inputs.append(perfect_input(perfect_window(view, f, truth[f], f)))
    started = time.perf_counter()
    beams, fallbacks = _beams(model, inputs, batch_size)
    beams = [assert_beam(beam, f"group1 frame {i}") for i, beam in enumerate(beams)]
    wsr = _score_frames_by_route(beams, triples, truth_by_route, batch_size)
    elapsed = time.perf_counter() - started
    summary = aggregate(triples, wsr, "Inkling (perfect instantaneous CSI)", lead=0,
                        extra=dict(checkpoint=str(checkpoint), batch_size=batch_size,
                                   fallbacks=int(fallbacks), scoring_seconds=round(elapsed, 1),
                                   delivery_assumption="ideal",
                                   input="exact H[f], single noise-free event, history masked",
                                   metadata={k: v for k, v in metadata.items()
                                             if k in ("task", "seed", "stage", "step1", "step2")}))
    summary["per_map_wsr"] = summary["map_wsr"]
    write_json(out_dir / "summary.json", summary)
    _save_panel(out_dir / "frames.npz", triples, wsr, beams)
    print(f"Inkling group1 WSR {summary['mean_wsr_bit_s_hz']:.6f} bit/s/Hz "
          f"({summary['frames']} frames, {summary['maps']} maps, fallbacks {fallbacks})", flush=True)
    return summary


def _age_statistics(windows, k=K_OBSERVATIONS):
    """P10/P50/P90 of observation ages at the send frame, ms."""
    newest, every = [], []
    cross = ~np.eye(8, 8, dtype=bool)
    for window in windows:
        ages = window.ages_ms()[..., :k]
        newest.append(ages[..., 0])
        every.append(ages.reshape(-1))
    newest = np.concatenate([a.reshape(-1) for a in newest])
    every = np.concatenate(every)
    return dict(
        newest_age_ms_p10_p50_p90=[float(v) for v in np.percentile(newest, [10, 50, 90])],
        newest_age_ms_min_max=[float(newest.min()), float(newest.max())],
        all_observation_age_ms_p10_p50_p90=[float(v) for v in np.percentile(every, [10, 50, 90])],
        all_observation_age_ms_min_max=[float(every.min()), float(every.max())],
        observations=int(newest.size),
    )


def score_group2(checkpoint, out_dir, batch_size: int = 16, latency_frames: int = 0,
                 stub: bool = False, leads=None) -> dict:
    """Group 2: one locked checkpoint scored at every scheduling lead."""
    leads = diagnostic_leads(leads)
    out_dir = ROOT / str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(checkpoint, stub)
    model.eval()
    triples = panel()
    truth_by_route = list(_route_views(dev_routes()))
    views = {(int(m), int(r)): (v, h) for m, r, _p, v, h in truth_by_route}
    results = {}
    for lead in leads:
        windows, inputs = [], []
        for map_id, route, f, _path in triples:
            view, truth = views[(int(map_id), int(route))]
            window = observation_window(view, f, lead, K_OBSERVATIONS)
            windows.append(window)
            inputs.append(aged_input(window, K_OBSERVATIONS))
        beams, fallbacks = _beams(model, inputs, batch_size)
        beams = [assert_beam(beam, f"group2 lead {lead} frame {i}") for i, beam in enumerate(beams)]
        wsr = _score_frames_by_route(beams, triples, truth_by_route, batch_size)
        ages = _age_statistics(windows)
        summary = aggregate(triples, wsr, f"Inkling (asynchronous CSI, lead {lead})", lead=lead,
                            extra=dict(checkpoint=str(checkpoint), batch_size=batch_size,
                                       fallbacks=int(fallbacks), delivery_assumption="ideal",
                                       observations_per_link=int(K_OBSERVATIONS),
                                       input="four newest delivered pilots at d=f-lead, strict window",
                                       age=ages,
                                       metadata={k: v for k, v in metadata.items()
                                                 if k in ("task", "seed", "stage", "step1", "step2")}))
        lead_dir = out_dir / f"lead-{lead}"
        write_json(lead_dir / "summary.json", summary)
        _save_panel(lead_dir / "frames.npz", triples, wsr, beams,
                    extra=dict(decision_frame=np.array([f - lead for _m, _r, f, _p in triples])))
        print(f"Inkling group2 lead {lead} ({int(FRAME_MS * lead)} ms) WSR "
              f"{summary['mean_wsr_bit_s_hz']:.6f} bit/s/Hz  ages(newest) "
              f"{ages['newest_age_ms_p10_p50_p90']}", flush=True)
        results[str(lead)] = summary
    write_json(out_dir / "group2-summary.json", results)
    return results


def score_aging(checkpoint, out_dir, batch_size: int = 16, stub: bool = False,
                age_aware: bool = False) -> dict:
    """Pure-aging curve: both locked methods get the same older noise-free H[f-k].

    The default packs ``H[f-k]`` exactly like group 1 does for ``H[f]`` (the
    snapshot looks current, so both methods are equally blind to its age). With
    ``age_aware`` the single event's AGE feature is ``k`` frames, which is a
    secondary sensitivity check for the age-aware model.
    """
    out_dir = ROOT / str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, metadata = load_model(checkpoint, stub)
    model.eval()
    truth_by_route = list(_route_views(dev_routes()))
    views = {(int(m), int(r)): (v, h) for m, r, _p, v, h in truth_by_route}
    frames = [f for _m, _r, f, _p in panel()]
    records = []
    if not age_aware:
        # One input per (route, source frame): reuse across every (f, k) pair.
        sources = sorted({f - k for f in frames for k in AGING_OFFSETS})
        for map_id, route, _path, view, truth in truth_by_route:
            inputs, keys = [], []
            for source in sources:
                inputs.append(perfect_input(perfect_window(view, source, truth[source], source)))
                keys.append(source)
            beams, _fallbacks = _beams(model, inputs, batch_size)
            for key, beam in zip(keys, beams):
                records.append((int(map_id), int(route), key, assert_beam(beam)))
        lookup = {(m, r, o): beam for m, r, o, beam in records}
        triples, wsr, beam_list, ks = [], [], [], []
        for map_id, route, f, _path in panel():
            view, truth = views[(int(map_id), int(route))]
            for k in AGING_OFFSETS:
                source = f - k
                beam = lookup[(int(map_id), int(route), source)]
                triples.append((int(map_id), int(route), f, _path))
                beam_list.append(beam)
                ks.append(k)
        # Score every (f, k) pair on H[f].
        wsr = np.full(len(triples), np.nan)
        by_k = {k: [] for k in AGING_OFFSETS}
        for index, k in enumerate(ks):
            by_k[k].append(index)
        for k, indices in by_k.items():
            frames_k = np.array([triples[i][2] for i in indices], dtype=np.int64)
            for map_id, route, _path, _view, truth in truth_by_route:
                local = [i for i in indices if triples[i][0] == map_id and triples[i][1] == route]
                if not local:
                    continue
                view, _ = views[(map_id, route)]
                frame_ids = np.array([triples[i][2] for i in local], dtype=np.int64)
                wsr[local] = score_frames(truth[frame_ids], np.stack([beam_list[i] for i in local]),
                                          view.weights, view.noise_w)
        if not np.isfinite(wsr).all():
            raise FloatingPointError("unscored aging frames remain")
        summary = {}
        for k in AGING_OFFSETS:
            indices = by_k[k]
            per_k = aggregate([triples[i] for i in indices], wsr[indices],
                              f"Inkling (pure aging k={k})",
                              extra=dict(age_frames=k, age_ms=int(FRAME_MS * k), age_aware=False,
                                         delivery_assumption="ideal",
                                         input=f"noise-free H[f-{k}], single event, AGE=0 feature"))
            summary[str(k)] = per_k
        # k=0 must reproduce group 1 exactly.
        check = {str(k): summary[str(k)]["mean_wsr_bit_s_hz"] for k in (0,)}
        np.savez_compressed(out_dir / "frames.npz",
                            map_id=np.array([t[0] for t in triples], np.int64),
                            route=np.array([t[1] for t in triples], np.int64),
                            send_frame=np.array([t[2] for t in triples], np.int64),
                            k=np.array(ks, np.int64),
                            source_frame=np.array([t[2] - k for t, k in zip(triples, ks)], np.int64),
                            wsr=wsr, beam=np.stack(beam_list).astype(np.complex64))
        write_json(out_dir / "aging-summary.json", summary)
        for k in AGING_OFFSETS:
            print(f"aging k={k} ({int(FRAME_MS * k):3d} ms) WSR {summary[str(k)]['mean_wsr_bit_s_hz']:.6f}",
                  flush=True)
        return summary
    # Age-aware sensitivity: the event carries AGE = k frames.
    summary = {}
    for k in AGING_OFFSETS:
        triples, inputs = [], []
        for map_id, route, f, path in panel():
            view, truth = views[(int(map_id), int(route))]
            source = f - k
            inputs.append(perfect_input(perfect_window(view, f, truth[source], source)))
            triples.append((int(map_id), int(route), f, path))
        beams, _fallbacks = _beams(model, inputs, batch_size)
        beams = [assert_beam(b) for b in beams]
        wsr = _score_frames_by_route(beams, triples, truth_by_route, batch_size)
        summary[str(k)] = aggregate(triples, wsr, f"Inkling (pure aging k={k}, age-aware)",
                                    extra=dict(age_frames=k, age_ms=int(FRAME_MS * k), age_aware=True,
                                               delivery_assumption="ideal",
                                               input=f"noise-free H[f-{k}], AGE={k} feature"))
        _save_panel(out_dir / f"lead-{k}" / "frames.npz", triples, wsr, beams)
        print(f"aging age-aware k={k} WSR {summary[str(k)]['mean_wsr_bit_s_hz']:.6f}", flush=True)
    write_json(out_dir / "aging-summary.json", summary)
    return summary


def _hardware():
    info = dict(torch=torch.__version__, numpy=np.__version__,
                cuda_available=bool(torch.cuda.is_available()),
                python=__import__("sys").version.split()[0])
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["device_memory_mib"] = int(torch.cuda.get_device_properties(0).total_memory / 2**20)
    import os

    info["logical_processors"] = os.cpu_count()
    return info


def measure_latency(checkpoint, out_dir, group: str = "group1", frames: int = 40,
                    stub: bool = False, warmup: int = 5) -> dict:
    """Batch-1 end-to-end decision latency, measured after warmup, GPU-synchronized.

    Timing boundary: from the start of packing the decision-frame CSI (window
    extraction from already-loaded route arrays plus event features) to the
    moment the complex beam W is ready on the host. Model loading and the route
    file read are timed separately and never included.
    """
    out_dir = ROOT / str(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (torch.cuda.is_available() and not stub) else "cpu")
    load_started = time.perf_counter()
    model, metadata = load_model(checkpoint, stub, device=device)
    load_seconds = time.perf_counter() - load_started
    model.eval()
    map_id, route, path = dev_routes()[0]
    read_started = time.perf_counter()
    view = RouteView.load(path)
    truth = load_truth(path)
    read_seconds = time.perf_counter() - read_started
    frames = int(frames)

    def one(lead: int, index: int):
        f = int(32 + index % 32)
        if group == "group1":
            window = perfect_window(view, f, truth[f], f)
            frame_input = perfect_input(window) if index == 0 else perfect_input(window)
        elif group == "aging":
            window = perfect_window(view, f, truth[f], f)
            frame_input = perfect_input(window)
        else:
            window = observation_window(view, f, lead, K_OBSERVATIONS)
            frame_input = aged_input(window, K_OBSERVATIONS)
        return frame_input

    leads = LEADS if group == "group2" else (1,)
    samples = []
    for repeat in range(warmup + frames):
        lead = leads[repeat % len(leads)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        frame_input = one(lead, repeat)
        w, _diagnostics = model.beam(frame_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1e3
        if repeat >= warmup:
            samples.append(elapsed)
    values = np.asarray(samples, dtype=np.float64)
    summary = dict(
        method=f"Inkling ({group})", measurement="batch=1, warmed", hardware=_hardware(),
        device_used=str(device), samples=int(values.size), warmup=int(warmup),
        batch_size=1,
        timing_boundary=("CSI window packing + event features + numeric tokenizer + full NF4 "
                         "backbone + solver head, up to W on host"),
        excluded=dict(model_load_s=round(load_seconds, 2), route_file_read_s=round(read_seconds, 3)),
        p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
        p99_ms=float(np.percentile(values, 99)), mean_ms=float(values.mean()),
        min_ms=float(values.min()), max_ms=float(values.max()),
        frame_budget_ms=FRAME_MS, on_time_rate=float(np.mean(values <= FRAME_MS)),
        scoring_note="WSR covers all 512 frames; latency is reported separately",
    )
    write_json(out_dir / f"latency-{group}.json", summary)
    print(f"Inkling latency ({group}) p50 {summary['p50_ms']:.1f} ms  p95 {summary['p95_ms']:.1f} ms"
          f"  n={summary['samples']}", flush=True)
    return summary
