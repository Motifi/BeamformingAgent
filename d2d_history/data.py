"""Physical data and the observation boundary for variable-length synchronous CSI."""
import json
from dataclasses import dataclass
from operator import index

import numpy as np

from d2d_beamforming.simulation import FRAME_SECONDS, ROOT, TX_POWER, data_path, panel


PROTOCOL = json.loads((ROOT / "protocol/history-csi-v1.json").read_bytes())
PROTOCOL_ID = PROTOCOL["id"]
HISTORY_LENGTHS = (*PROTOCOL["initial_history_lengths"], PROTOCOL["conditional_history_length"])


def history(channel, send_frame, k):
    """Copy the entire permitted H[f-k:f], with no backing reference to the recording."""
    f, k = index(send_frame), index(k)
    h = np.asarray(channel)
    if k not in HISTORY_LENGTHS:
        raise ValueError(f"Unregistered history length {k}")
    if h.ndim != 4 or h.shape[1:] != (8, 8, 4) or not np.iscomplexobj(h):
        raise ValueError("Expected complex H[frame,rx=8,tx=8,port=4]")
    if not k <= f <= len(h):
        raise ValueError(f"Incomplete {k}-frame observation at send frame {f}")
    snapshot = h[f-k:f].copy(order="C")
    snapshot.setflags(write=False)
    return snapshot


@dataclass(frozen=True)
class Route:
    """Offline recording. Only history(...) and registered system quantities go to inference."""
    map_id: int
    route_id: int
    h: np.ndarray
    weights: np.ndarray
    noise_w: float
    frames: np.ndarray


def load_routes(split):
    """Load and verify one registered training or development panel, in manifest order."""
    if split not in ("train", "dev"):
        raise ValueError("Development loaders accept train or dev only")
    cohort = panel(split)
    spec = PROTOCOL["panels"][split]
    if ((cohort.first_frame, cohort.last_frame) != (spec["first_frame"], spec["last_frame"])
            or cohort.frame_seconds != PROTOCOL["frame_seconds"]
            or FRAME_SECONDS != PROTOCOL["prediction_seconds"]
            or TX_POWER != PROTOCOL["tx_power_w"]
            or len({m for m, _, _ in cohort.entries}) != spec["maps"]
            or len(cohort.entries) != spec["maps"] * spec["routes_per_map"]):
        raise ValueError(f"Variable history registration differs from the {split} panel")
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    frames.setflags(write=False)
    routes = []
    for (m, r, relative), geo in zip(cohort.verified_entries(), cohort.geometry_hashes, strict=True):
        with np.load(data_path(ROOT / relative), allow_pickle=False) as raw:
            if (int(raw["map_id"]), int(raw["route"]), str(raw["geometry_sha256"])) != (m, r, geo):
                raise ValueError(f"Unexpected route or geometry in {relative}")
            np.testing.assert_array_equal(raw["axes"], ["time", "rx", "tx", "tx_port"])
            h, time = raw["h"], raw["time"]
            weights, noise = raw["weights"], float(raw["noise_w"])
            if (h.shape != (len(time), 8, 8, 4) or not np.iscomplexobj(h) or not np.isfinite(h).all()
                    or frames[0] < max(HISTORY_LENGTHS) or frames[-1] >= len(h)
                    or weights.shape != (8,) or not np.isfinite(weights).all() or (weights < 0).any()
                    or not np.isfinite(noise) or noise <= 0 or float(raw["power_w"]) != TX_POWER):
                raise ValueError(f"Invalid physical inputs or scoring window in {relative}")
            np.testing.assert_allclose(time, np.arange(len(h)) * FRAME_SECONDS, rtol=0, atol=1e-9)
        routes.append(Route(m, r, h, weights, noise, frames))
    return routes
