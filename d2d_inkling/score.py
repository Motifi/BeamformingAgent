"""Independent scoring entry for the new model, reusing the physical WSR scorer.

Every send frame is scored under ideal delivery using its own predicted beam.
Beams are recorded with map, route, decision frame, send frame and complex W.
Optional batch-1 latency measurements cover pilot packing to beam readiness
and are reported separately from WSR.
"""
import time
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import panel as registered_panel

from .data import RouteTrajectory
from .model import InklingBeamformer, load_checkpoint
from .schema import FRAME_SECONDS, ROOT


def score_panel(model: InklingBeamformer, entries, first_frame: int, last_frame: int,
                records_path: str | Path | None = None, batch_size: int = 1,
                latency_frames: int = 0, *, frame_seconds: float = FRAME_SECONDS,
                max_frames: int | None = None) -> dict:
    """Score every send frame under ideal delivery, then average trajectories and maps.

    ``batch_size`` > 1 amortizes the backbone's per-forward dequantization cost
    across frames. A positive ``latency_frames`` measures batch-1 latency on
    that many leading frames without affecting which frames contribute to WSR.
    """
    if last_frame < first_frame or first_frame < 1 or frame_seconds <= 0:
        raise ValueError("Expected a positive frame period and a valid next-frame scoring interval")
    entries = list(entries)
    if len({(m, r) for m, r, _ in entries}) != len(entries) or not entries:
        raise ValueError("Expected a nonempty panel of unique map/route pairs")
    if batch_size < 1 or latency_frames < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Invalid batch size, latency sample count or frame limit")
    k_events = int(model.config.k_events)
    model.eval()
    total = len(entries) * (last_frame - first_frame + 1)
    count = total if max_frames is None else min(max_frames, total)
    latency_count = min(latency_frames, count)

    first_beam_means = {}
    latencies, rows, beams = [], {name: [] for name in (
        "map", "route", "decision_frame", "send_frame", "wsr", "latency_ms", "fallback")}, []

    def record(map_id, route, f, w, wsr, latency_ms, fallback):
        rows["map"].append(map_id)
        rows["route"].append(route)
        rows["decision_frame"].append(f - 1)
        rows["send_frame"].append(f)
        rows["wsr"].append(float(wsr))
        rows["latency_ms"].append(float(latency_ms))
        rows["fallback"].append(int(fallback))
        if records_path is not None:
            beams.append(w)

    for map_id, route, path in entries:
        remaining = count - len(rows["wsr"])
        if remaining == 0:
            break
        end = min(last_frame + 1, first_frame + remaining)
        with RouteTrajectory(path) as traj:
            f = first_frame
            first_beam_values = []
            while f < end:
                timed = len(rows["wsr"]) < latency_count
                stop = min(f + (1 if timed else batch_size), end)
                decisions = range(f - 1, stop - 1)
                started = time.perf_counter() if timed else None
                frames = [traj.frame_input(d, k_events) for d in decisions]
                if len(frames) == 1:
                    w, diagnostics = model.beam(frames[0])
                    predicted = [w]
                    fallback_counts = [diagnostics["fallback_directions"]]
                else:
                    predicted, diagnostics = model.beams(frames)
                    fallback_counts = diagnostics["fallbacks_per_frame"]
                latency_ms = -1.0
                if timed:
                    latency_ms = (time.perf_counter() - started) * 1e3
                    latencies.append(latency_ms)
                if f == first_frame:
                    first_beam = predicted[0].copy()
                h = traj.true_channel[f:stop]
                wsrs = score_physical(h, np.stack(predicted), traj.weights, traj.noise_w)[1]
                fixed = np.broadcast_to(first_beam, (len(h), *first_beam.shape))
                first_beam_values.extend(score_physical(h, fixed, traj.weights, traj.noise_w)[1])
                for send, w, wsr, fallback in zip(range(f, stop), predicted, wsrs, fallback_counts, strict=True):
                    record(map_id, route, send, w, wsr, latency_ms, fallback)
                f = stop
            first_beam_means[(map_id, route)] = float(np.mean(first_beam_values))

    # Trajectory mean, then equal-weight map mean.
    route_wsr = {}
    for map_id, route, wsr in zip(rows["map"], rows["route"], rows["wsr"]):
        route_wsr.setdefault((map_id, route), []).append(wsr)
    route_means = {key: float(np.mean(values)) for key, values in route_wsr.items()}
    measured = np.asarray(latencies, dtype=np.float64)
    budget_ms = frame_seconds * 1e3
    latency_summary = dict(
        measured_frames=len(measured),
        scope=("all_scored_frames" if len(measured) == count else "leading_frames") if len(measured) else "none",
        measured_batch_size=1 if len(measured) else None,
        p50=float(np.percentile(measured, 50)) if len(measured) else None,
        p95=float(np.percentile(measured, 95)) if len(measured) else None,
        p99=float(np.percentile(measured, 99)) if len(measured) else None,
        mean=float(np.mean(measured)) if len(measured) else None,
        frame_budget_ms=budget_ms,
        on_time_rate=float(np.mean(measured <= budget_ms)) if len(measured) else None,
        batch_size=batch_size,
    )
    summary = dict(
        delivery_assumption="ideal",
        frames=len(rows["wsr"]), routes=len(route_wsr), maps=len(set(rows["map"])),
        first_frame=first_frame, last_frame=last_frame,
        frame_wsr_std_bit_s_hz=float(np.std(rows["wsr"])),
        mean_wsr_bit_s_hz=mean_wsr_by_map(route_means),
        route_wsr={f"{m}-{r}": value for (m, r), value in route_means.items()},
        first_beam_wsr_bit_s_hz=mean_wsr_by_map(first_beam_means),
        route_first_beam_wsr={f"{m}-{r}": value for (m, r), value in first_beam_means.items()},
        latency_ms=latency_summary,
        fallbacks=int(sum(rows["fallback"])),
    )
    if records_path is not None:
        records_path = Path(records_path)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        latency_array = np.asarray(rows["latency_ms"], dtype=np.float64)
        latency_array[latency_array < 0] = np.nan
        np.savez_compressed(
            records_path,
            map_id=np.asarray(rows["map"], dtype=np.int64),
            route=np.asarray(rows["route"], dtype=np.int64),
            decision_frame=np.asarray(rows["decision_frame"], dtype=np.int64),
            send_frame=np.asarray(rows["send_frame"], dtype=np.int64),
            wsr=np.asarray(rows["wsr"], dtype=np.float64),
            latency_ms=latency_array,
            fallback=np.asarray(rows["fallback"], dtype=np.int64),
            beam=np.stack(beams).astype(np.complex64),
            first_frame=first_frame, last_frame=last_frame,
        )
        summary["records"] = str(records_path)
    return summary


def load_model(checkpoint: str | Path, stub: bool = False, backbone_name: str | None = None) -> InklingBeamformer:
    model, _ = load_checkpoint(checkpoint, stub=stub, backbone_name=backbone_name)
    return model


def score(checkpoint: str | Path, panel: str, out_dir: str | Path | None, stub: bool = False,
          release_holdout: bool = False, max_routes: int = 0, batch_size: int = 1,
          latency_frames: int = 0, backbone_name: str | None = None) -> dict:
    """Score the development panel (f=25..63) or, after config lock, the 12 holdout maps."""
    if panel not in ("dev", "holdout"):
        raise ValueError(f"Unknown scoring panel {panel}")
    if panel == "holdout" and not release_holdout:
        raise PermissionError("The 12 holdout maps are reserved; pass --release-holdout "
                              "only after the configuration is locked.")
    if max_routes < 0:
        raise ValueError("max_routes must be nonnegative")
    cohort = registered_panel(panel)
    entries = cohort.verified_entries()
    selected = entries[:max_routes] if max_routes else entries
    complete = len(selected) == len(cohort.entries)
    model = load_model(checkpoint, stub, backbone_name)
    run_name = "inkling" if model.backbone.name == "stub" else model.backbone.name
    out_dir = Path(out_dir) if out_dir is not None else Path("results") / run_name / "score"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = panel if complete else f"{panel}-first-{len(selected)}-routes"
    entries = [(m, r, ROOT / p) for m, r, p in selected]
    summary = score_panel(model, entries, cohort.first_frame, cohort.last_frame,
                          records_path=out_dir / f"beam-records-{tag}.npz",
                          batch_size=batch_size, latency_frames=latency_frames,
                          frame_seconds=cohort.frame_seconds)
    summary.update(panel=panel, panel_id=cohort.id,
                   panel_scope="full" if complete else "route_prefix",
                   registered_routes=len(cohort.entries), registered_frames=cohort.scored_frames,
                   backbone=model.backbone.name, base_revision=model.backbone.revision,
                   pilot_event_slots=model.config.k_events,
                   max_delivered_pilots_per_link=model.config.k_events + 1)
    return summary
