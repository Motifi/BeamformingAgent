"""Rescore the six archived seed-0 pilots on the registered development panel.

Raw H and pilots have axes [frame, Rx, Tx, port] and complex row channels.
The decision at d=f-1 yields physical W[Tx, port] in sqrt(watts) for send
frame f. Each Tx uses 0.1 mW. WSR counts every scheduled frame under ideal
delivery. Archived batch-one timing samples are reported separately.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from d2d_horizon.panel import RouteView, load_truth
from .metrics import mean_wsr_by_map, score_physical
from .simulation import ROOT, TX_POWER, file_digest, latest_pilots, panel


# Fixed identities of the historical records. A fresh score belongs to a new run.
ARCHIVES = {
    ("inkling", "postfix-pilot-s0-stage1-frozen-backbone"): "3a6494a5b7a99ff1de9edcddebe1f9ed19c60dbc76818fe65a6df3d6c20dc6a4",
    ("inkling", "postfix-pilot-s0-stage2-qlora"): "02a53998040ee751c500a65ad1fe0be4eceda3de067e44eedca71a14d8730952",
    ("delphi-273m", "pilot-s0-stage1-frozen-backbone"): "eaa91b8fbd6b710981d984dc0bc2bff373fa05aada71dc52a371fc149c214bd8",
    ("delphi-273m", "pilot-s0-stage2-lora"): "8ea4ecad227a27f8a86c613d45125e6bd8d96762b9f69cde298b2f2fcf41292f",
    ("lfm2-230m", "pilot-s0-stage1-frozen-backbone"): "9dd45d612223b0162340055ee361682501301ea2a610dbbca9b8192549db6aab",
    ("lfm2-230m", "pilot-s0-stage2-lora"): "246d39d7a0e73aa027b90b926e8e8f719b72c66fac230234b6777bf8d5343f4e",
}
MRT = "latest-direct-pilot-mrt"


def load_record(path, expected_hash, expected_keys, first, last):
    """Check the archive schema and align rows by physical opportunity."""
    if file_digest(path) != expected_hash:
        raise ValueError(f"Unexpected beam archive SHA-256: {path}")
    n = len(expected_keys)
    schema = {name: (np.int64, (n,)) for name in
              ("map_id", "route", "decision_frame", "send_frame", "fallback")}
    schema.update(first_frame=(np.int64, ()), last_frame=(np.int64, ()),
                  beam=(np.complex64, (n, 8, 4)), wsr=(np.float64, (n,)),
                  latency_ms=(np.float64, (n,)))
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(schema):
            raise ValueError(f"Unexpected NPZ fields in {path}")
        data = {name: archive[name] for name in schema}
    for name, (dtype, shape) in schema.items():
        if data[name].dtype != dtype or data[name].shape != shape:
            raise ValueError(f"Invalid {name} dtype or shape in {path}")
    if (int(data["first_frame"]), int(data["last_frame"])) != (first, last):
        raise ValueError(f"Wrong registered frame interval in {path}")
    if not np.array_equal(data["decision_frame"], data["send_frame"] - 1):
        raise ValueError(f"Wrong decision frame in {path}")
    keys = zip(data["map_id"], data["route"], data["send_frame"], strict=True)
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != n or set(index) != set(expected_keys):
        raise ValueError(f"Duplicate, missing or foreign frame in {path}")
    for name in ("beam", "wsr"):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name} in {path}")
    times = data["latency_ms"]
    if np.isinf(times).any() or (times < 0).any() or (data["fallback"] < 0).any():
        raise ValueError(f"Invalid latency or fallback in {path}")
    order = [index[key] for key in expected_keys]
    return {key: data[key][order] for key in ("beam", "wsr", "latency_ms", "fallback")}


def direct_mrt(view, frames):
    """Conjugate the latest delivered direct row at each Tx and normalize power."""
    latest = latest_pilots(frames - 1, view.period, view.delay).diagonal(axis1=-2, axis2=-1)
    rows = np.zeros((*latest.shape, 4), dtype=np.complex128)
    frame, tx = np.nonzero(latest >= 0)
    rows[frame, tx] = view.pilot_obs[latest[frame, tx], tx, tx].conj()
    norm = np.linalg.norm(rows, axis=-1, keepdims=True)
    unit = np.zeros_like(rows)
    unit[..., -1] = 1  # Fixed direction if the direct pilot is absent or all-zero.
    np.divide(rows, norm, out=unit, where=norm > 0)
    return (unit * np.sqrt(TX_POWER)).astype(np.complex64)


def aggregate(route_wsr):
    by_map = {}
    for (map_id, _), value in route_wsr.items():
        by_map.setdefault(map_id, []).append(value)
    map_wsr = {str(m): float(np.mean(values)) for m, values in by_map.items()}
    return dict(mean_wsr_bit_s_hz=mean_wsr_by_map(route_wsr), map_wsr=map_wsr,
                route_wsr={f"{m}-{r}": value for (m, r), value in route_wsr.items()})


def compare():
    cohort = panel("dev")
    entries = cohort.verified_entries()
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    keys = [(m, r, int(f)) for m, r, _ in entries for f in frames]
    records, methods = {}, {}
    budget_ms = cohort.frame_seconds * 1000
    for (model, run), digest in ARCHIVES.items():
        relative = Path("results") / model / "score" / run / "beam-records-dev.npz"
        name = f"{model}/{run}"
        data = load_record(ROOT / relative, digest, keys, cohort.first_frame, cohort.last_frame)
        records[name] = data
        times = data["latency_ms"]
        indices = np.flatnonzero(np.isfinite(times))
        measured = times[indices]
        scope = "none"
        if len(measured):
            if len(measured) == len(times):
                scope = "all_scored_frames"
            else:
                scope = "leading_frames" if np.array_equal(indices, np.arange(len(indices))) else "frame_subset"
        methods[name] = dict(kind="archived_model", seed=0, record=relative.as_posix(),
                             sha256=digest, fallbacks=int(data["fallback"].sum()),
                             latency_ms=dict(source="archived_batch_one", scope=scope, measured_frames=len(measured),
                                             warmup_status="not_recorded" if len(measured) else None,
                                             first_scored_frame_ms=float(times[0]) if np.isfinite(times[0]) else None,
                                             on_time_frames=int((measured <= budget_ms).sum()),
                                             p50=float(np.median(measured)) if len(measured) else None,
                                             p95=float(np.percentile(measured, 95)) if len(measured) else None))
    methods[MRT] = dict(kind="causal_diagnostic", latency_ms=None)
    routes = {name: {} for name in methods}
    for i, (m, r, path) in enumerate(entries):
        view = RouteView.load(path)
        if (view.map_id, view.route) != (m, r):
            raise ValueError(f"Raw route identity mismatch: {path}")
        np.testing.assert_allclose(view.time[frames], frames * cohort.frame_seconds, rtol=0, atol=1e-7)
        mrt = direct_mrt(view, frames)
        h = load_truth(path)[frames]
        sl = slice(i * len(frames), (i + 1) * len(frames))
        for name, method in methods.items():
            beams = mrt if name == MRT else records[name]["beam"][sl]
            _, values, _ = score_physical(h, beams, view.weights, view.noise_w)
            if method["kind"] == "archived_model":
                np.testing.assert_allclose(values, records[name]["wsr"][sl], rtol=2e-10, atol=2e-10,
                                           err_msg=f"Saved WSR differs for {name} on {m}-{r}")
            routes[name][m, r] = float(np.mean(values))
    for name, method in methods.items():
        method.update(aggregate(routes[name]))
    return dict(panel_id=cohort.id, delivery_assumption="ideal", frame_budget_ms=budget_ms,
                first_frame=cohort.first_frame, last_frame=cohort.last_frame,
                frames=cohort.scored_frames, maps=len({m for m, _, _ in entries}), routes=len(entries),
                channel_sha256={Path(path).as_posix(): digest
                                for (_, _, path), digest in zip(entries, cohort.channel_hashes, strict=True)},
                methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true", help="Write results/simulation/dev.json")
    args = parser.parse_args()
    summary = compare()
    print(f"{summary['panel_id']} | {summary['maps']} maps, {summary['routes']} routes, "
          f"{summary['frames']} frames, ideal delivery")
    for name, method in summary["methods"].items():
        print(f"{name:52s} {method['mean_wsr_bit_s_hz']:10.6f} bit/s/Hz")
    if args.write_results:
        output = ROOT / "results/simulation/dev.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        stream = NamedTemporaryFile(dir=output.parent, suffix=".tmp", mode="w",
                                    encoding="utf-8", newline="\n", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(content)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        print(output)


if __name__ == "__main__":
    main()
