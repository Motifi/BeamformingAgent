"""Verify the registered mobile maps and score W on the true transmit channels using NumPy."""
import csv
import json

import numpy as np

from .metrics import mean_wsr_by_map, score_physical
from .simulation import REGISTRATION, ROOT, TX_POWER, data_path, file_digest, latest_pilots, panel


def protocol():
    record = json.loads((ROOT / "protocol/wmmse.json").read_bytes())
    registered = panel("holdout")
    entries = tuple((r["map"], r["route"], r["channel"]) for r in record["routes"])
    if (entries != registered.entries or tuple(r["channel_sha256"] for r in record["routes"]) != registered.channel_hashes
            or (record["first_frame"], record["last_frame"]) != (registered.first_frame, registered.last_frame)
            or record["frame_seconds"] != registered.frame_seconds
            or record["tx_power_w"] != TX_POWER):
        raise ValueError("WMMSE registration disagrees with the shared holdout panel")
    return record


def verified_file(entry, name):
    path = data_path(ROOT / entry[name])
    if file_digest(path) != entry[name + "_sha256"]:
        raise ValueError(f"Registered {name} changed for map {entry['map']}: {path}")
    return path


def route_scores(entry, experiment):
    frames = np.arange(experiment["first_frame"], experiment["last_frame"] + 1)
    with np.load(verified_file(entry, "channel"), allow_pickle=False) as scene:
        if (int(scene["map_id"]), int(scene["route"])) != (entry["map"], entry["route"]):
            raise ValueError("Unexpected raw channel identity")
        np.testing.assert_allclose(float(scene["power_w"]), TX_POWER, rtol=1e-9, atol=0)
        noise = float(scene["noise_w"])
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("Expected positive receiver noise power in watts")
        np.testing.assert_allclose(scene["time"][frames], frames * experiment["frame_seconds"], atol=1e-7)
        h, weight = scene["h"][frames], scene["weights"]
        delay, period = scene["delay"], scene["period"]
        latest = latest_pilots(frames - 1, period, delay)
        geometry = str(scene["geometry_sha256"])
    with np.load(verified_file(entry, "beam"), allow_pickle=False) as saved:
        if (int(saved["map_id"]), int(saved["route"])) != (entry["map"], entry["route"]):
            raise ValueError("Unexpected beam identity")
        if str(saved["source_sha256"]) != entry["channel_sha256"] or str(saved["geometry"]) != geometry:
            raise ValueError("Beam provenance differs from the registered raw channel")
        if json.loads(str(saved["wmmse_budget"])) != experiment["budget"]:
            raise ValueError("Archived WMMSE budget differs from the registration")
        np.testing.assert_array_equal(saved["frames"], frames)
        np.testing.assert_array_equal(saved["quality_observation"], frames - 1)
        np.testing.assert_array_equal(saved["quality_latest_pilot"], latest)
        np.testing.assert_array_equal(saved["weights"], weight)
        rates, wsr, power = score_physical(h, saved["quality_beam"], weight, noise)
        np.testing.assert_allclose(power, saved["quality_power_w"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(rates, saved["quality_rates"], rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(wsr, saved["quality_wsr"], rtol=2e-10, atol=2e-10)
        iterations = saved["wmmse_iterations"]
    # Check the frozen solver inputs against the same causal clock.
    with np.load(verified_file(entry, "posterior"), allow_pickle=False) as post:
        if ((int(post["map_id"]), int(post["route"])) != (entry["map"], entry["route"])
                or str(post["route_sha256"]) != entry["channel_sha256"]):
            raise ValueError("Frozen posterior belongs to a different route")
        np.testing.assert_array_equal(post["frames"], frames)
        np.testing.assert_array_equal(post["decision_frames"], frames - 1)
        np.testing.assert_array_equal(post["latest_pilot"], latest)
        np.testing.assert_array_equal(post["weights"], weight)
    return frames, rates, wsr, iterations


def evaluate():
    experiment = protocol()
    frame_rows, route_rows = [], []
    for row in experiment["routes"]:
        frames, rates, wsr, iterations = route_scores(row, experiment)
        common = {key: row[key] for key in ("map", "route", "family")}
        route_rows.append(dict(**common, frames=len(frames), wsr=float(wsr.mean())))
        for i, frame in enumerate(frames):
            frame_rows.append(dict(**common, transmit_frame=int(frame), decision_frame=int(frame - 1),
                                   iterations=int(iterations[i]), wsr=float(wsr[i]),
                                   **{f"rx{rx}": float(rate) for rx, rate in enumerate(rates[i])}))
    value = mean_wsr_by_map({(r["map"], r["route"]): r["wsr"] for r in route_rows})
    np.testing.assert_allclose(value, experiment["mean_wsr"], rtol=0, atol=2e-12)
    summary = dict(method=experiment["method"], panel_id=panel("holdout").id,
                   delivery_assumption=REGISTRATION["delivery_assumption"], maps=len({r["map"] for r in route_rows}),
                   routes=len(route_rows), scored_frames=len(frame_rows), first_frame=experiment["first_frame"],
                   last_frame=experiment["last_frame"], mean_wsr_bit_s_hz=value,
                   latency_ms=dict(scope="none", measured_frames=0))
    return summary, route_rows, frame_rows


def write_scores(summary, route_rows, frame_rows):
    output = ROOT / "results/wmmse"
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("routes.csv", route_rows), ("frames.csv", frame_rows)):
        target = output / filename
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)
    dest = output / "summary.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(dest)
