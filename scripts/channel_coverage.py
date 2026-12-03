"""Count visibility transitions within the registered training and development scoring windows."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from d2d_beamforming.simulation import ROOT, data_path, latest_pilots, panel


def visibility(los):
    """Summarize one route and one class of links over consecutive send frames."""
    before, after = los[:-1], los[1:]
    changes = before != after
    return {
        "route_links": los.shape[1],
        "route_links_with_change": int(changes.any(axis=0).sum()),
        "link_frame_pairs": int(changes.size),
        "los_to_nlos": int((before & ~after).sum()),
        "nlos_to_los": int((~before & after).sum()),
    }


def summarize_visibility(records):
    totals = {k: sum(record[k] for _, record in records) for k in records[0][1]}
    changed_maps = [map_id for map_id, record in records if record["route_links_with_change"]]
    return {
        **totals,
        "changes": totals["los_to_nlos"] + totals["nlos_to_los"],
        "routes_with_change": len(changed_maps),
        "maps_with_change": len(set(changed_maps)),
    }


def distribution(values):
    values = np.concatenate(values)
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def split_coverage(name):
    cohort = panel(name)
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    expected = np.eye(8, dtype=bool)
    links = {"direct": [], "interference": []}
    speeds, ages = [], []
    for m, _, relative in cohort.verified_entries():
        with np.load(data_path(ROOT / relative), allow_pickle=False) as scene:
            los = scene["los"][frames]
            if los.dtype != np.bool_ or los.shape != (len(frames), 8, 8):
                raise ValueError(f"Unexpected visibility grid in {relative}")
            for group, selector in (("direct", expected), ("interference", ~expected)):
                links[group].append((m, visibility(los[:, selector])))
            velocities = scene["velocity"]
            if velocities.shape != (8, 3) or not np.isfinite(velocities).all():
                raise ValueError(f"Unexpected receiver velocities in {relative}")
            speeds.append(np.linalg.norm(velocities, axis=1))
            newest = latest_pilots(frames - 1, scene["period"], scene["delay"])
            if (newest < 0).any():
                raise ValueError(f"No delivered pilot within the scoring window in {relative}")
            ages.append(((frames[:, None, None] - newest) * (1000 * cohort.frame_seconds)).ravel())
    return {
        "panel_id": cohort.id,
        "route_sha256_verified": True,
        "maps": len({m for m, _, _ in cohort.entries}),
        "routes": len(cohort.entries),
        "first_send_frame": cohort.first_frame,
        "last_send_frame": cohort.last_frame,
        "send_frames": cohort.scored_frames,
        "successive_frame_pairs_per_route": len(frames) - 1,
        "scored_time_span_s_per_route": (len(frames) - 1) * cohort.frame_seconds,
        "visibility": {label: summarize_visibility(records) for label, records in links.items()},
        "receiver_speed_m_per_s": distribution(speeds),
        "newest_pilot_age_at_send_ms": distribution(ages),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true", help="Write results/simulation/train-dev-coverage.json")
    args = parser.parse_args()
    result = {name: split_coverage(name) for name in ("train", "dev")}
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write_results:
        path = ROOT / "results/simulation/train-dev-coverage.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        output = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False)
        temporary = Path(output.name)
        try:
            with output:
                output.write(content)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(content, end="")


if __name__ == "__main__":
    main()
