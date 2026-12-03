"""Verify the raw simulation archives and summarize the physical conditions of the development set."""
import json
from collections import Counter

import numpy as np

from .simulation import REGISTRATION, ROOT, TX_POWER, data_path, latest_pilots, panel


def audit():
    report = {"protocol": REGISTRATION["id"], "delivery_assumption": "ideal", "panels": {}}
    ages = Counter()
    changed_scored, changed_full_route, direct_links = 0, 0, 0
    for name in REGISTRATION["panels"]:
        selected = panel(name)
        frames = np.arange(selected.first_frame, selected.last_frame + 1)
        noises, carriers = set(), set()
        for (m, r, path), geometry in zip(selected.verified_entries(), selected.geometry_hashes, strict=True):
            with np.load(data_path(ROOT / path), allow_pickle=False) as scene:
                if (int(scene["map_id"]), int(scene["route"]), str(scene["geometry_sha256"])) != (m, r, geometry):
                    raise ValueError(f"Route or geometry mismatch in {path}")
                time = scene["time"]
                np.testing.assert_allclose(time, np.arange(len(time)) * selected.frame_seconds, rtol=0, atol=1e-9)
                if frames[-1] >= len(time) or float(scene["power_w"]) != TX_POWER:
                    raise ValueError(f"Invalid send frames or Tx power in {path}")
                np.testing.assert_array_equal(scene["axes"], ["time", "rx", "tx", "tx_port"])
                for key in ("h", "pilot_obs"):
                    array = scene[key]
                    if array.shape != (len(time), 8, 8, 4) or not np.iscomplexobj(array) or not np.isfinite(array).all():
                        raise ValueError(f"Invalid {key} in {path}")
                for key, shape in (("weights", (8,)), ("noise_w", ()), ("pilot_variance", (8, 8))):
                    value = scene[key]
                    if (value.shape != shape or not np.isfinite(value).all() or np.any(value < 0)
                            or (key != "weights" and np.any(value == 0))):
                        raise ValueError(f"Invalid {key} in {path}")
                noises.add(float(scene["noise_w"]))
                carriers.add(float(scene["carrier_hz"]))
                latest = latest_pilots(frames - 1, scene["period"], scene["delay"])
                if np.any(latest < 0):
                    raise ValueError(f"Missing delivered pilot on the registered scoring interval in {path}")
                if name == "dev":
                    age, count = np.unique(frames[:, None, None] - latest, return_counts=True)
                    ages.update(dict(zip(age.tolist(), count.tolist(), strict=True)))
                    direct = scene["los"].diagonal(axis1=1, axis2=2)
                    changed_full_route += int((direct[1:] != direct[:-1]).any(axis=0).sum())
                    scored = direct[frames]
                    changed_scored += int((scored[1:] != scored[:-1]).any(axis=0).sum())
                    direct_links += direct.shape[1]
        report["panels"][name] = dict(id=selected.id, maps=len({m for m, _, _ in selected.entries}),
                                      routes=len(selected.entries), first_send_frame=int(frames[0]),
                                      last_send_frame=int(frames[-1]), scored_frames=selected.scored_frames,
                                      receiver_noise_w=sorted(noises), carrier_hz=sorted(carriers))
    report["dev_channel_conditions"] = dict(
        newest_pilot_age_at_send_histogram_frames=dict(sorted(ages.items())),
        link_frames=sum(ages.values()), direct_route_links=direct_links,
        direct_route_links_with_los_change_in_scored_frames=changed_scored,
        direct_route_links_with_los_change_in_full_routes=changed_full_route)
    return report


def run_audit(write_results=False):
    result = audit()
    if write_results:
        target = ROOT / "results/simulation/audit.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
    for layer in result["panels"].values():
        print(f"{layer['id']}  {layer['maps']} maps, {layer['routes']} routes, {layer['scored_frames']:,} send frames")
