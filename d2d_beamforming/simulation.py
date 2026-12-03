"""Registered next-frame simulation panels shared by training and physical scorers."""
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REGISTRATION = json.loads((ROOT / "protocol/simulation.json").read_bytes())
FRAME_SECONDS = REGISTRATION["frame_seconds"]
TX_POWER = REGISTRATION["tx_power_w"]


def dataset_root() -> Path:
    """Physical data directory for this run, independently of the checkout."""
    configured = os.environ.get("BEAMFORMING_DATA_ROOT")
    if configured is None:
        try:
            configured = (ROOT / ".research/data-root.txt").read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            return ROOT / "data"
    directory = Path(configured.strip()).expanduser()
    if not directory.is_absolute():
        raise ValueError(f"The configured dataset root must be an absolute path: {configured!r}")
    return directory


def data_path(path: str | Path) -> Path:
    """Map a registered data/... name or its checkout path to the active drive."""
    original = Path(path)
    normalized = Path(os.path.normpath(original))
    prefix = ROOT / "data" if normalized.is_absolute() else Path("data")
    if normalized.is_relative_to(prefix):
        return dataset_root() / normalized.relative_to(prefix)
    return original


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Panel:
    id: str
    first_frame: int
    last_frame: int
    frame_seconds: float
    entries: tuple[tuple[int, int, str], ...]
    channel_hashes: tuple[str, ...]
    geometry_hashes: tuple[str, ...]

    @property
    def scored_frames(self):
        return len(self.entries) * (self.last_frame - self.first_frame + 1)

    def verified_entries(self):
        for (_, _, relative), expected in zip(self.entries, self.channel_hashes, strict=True):
            if file_digest(data_path(ROOT / relative)) != expected:
                raise ValueError(f"Channel archive differs from {self.id}: {relative}")
        return self.entries


@cache
def _registered_panels():
    splits = json.loads((ROOT / REGISTRATION["splits"]).read_bytes())
    if (REGISTRATION["decision_lead_frames"] != 1 or REGISTRATION["delivery_assumption"] != "ideal"
            or REGISTRATION["latency_budget_seconds"] != FRAME_SECONDS
            or REGISTRATION["aggregation"] != ["mean_over_send_frames", "equal_routes_within_map", "equal_maps"]):
        raise ValueError("Unsupported next-frame scoring protocol")
    panels = {}
    seen_maps, seen_geometries = set(), set()
    for name, spec in REGISTRATION["panels"].items():
        rows = splits[name]
        entries = tuple((row["map"], row["route"], row["path"]) for row in rows)
        keys = [(m, r) for m, r, _ in entries]
        counts = Counter(m for m, _ in keys)
        geometries = tuple(row["geometry_sha256"] for row in rows)
        maps_and_geometries = {(row["map"], row["geometry_sha256"]) for row in rows}
        if (len(set(keys)) != len(keys) or len(counts) != spec["maps"]
                or set(counts.values()) != {spec["routes_per_map"]}
                or len(set(geometries)) != len(counts) or len(maps_and_geometries) != len(counts)):
            raise ValueError(f"Unexpected map, geometry or route membership in {name}")
        if seen_maps.intersection(counts) or seen_geometries.intersection(geometries):
            raise ValueError(f"Map or geometry reused across splits in {name}")
        seen_maps.update(counts)
        seen_geometries.update(geometries)
        panels[name] = Panel(f'{REGISTRATION["id"]}/{name}', spec["first_frame"], spec["last_frame"],
                             FRAME_SECONDS, entries, tuple(r["sha256"] for r in rows), geometries)
    return panels


def panel(name):
    """Select the registered send frames and ordered raw trajectories of a split."""
    return _registered_panels()[name]


def latest_pilots(decision_frames, period, delay):
    """Newest arrived sample index per decision and link, or -1 before the first arrival."""
    decisions = np.asarray(decision_frames)
    period, delay = np.asarray(period), np.asarray(delay)
    if (decisions.ndim > 1 or period.shape != (8, 8) or delay.shape != (8, 8)
            or any(a.dtype.kind not in "iu" for a in (decisions, period, delay))
            or np.any(period < 1) or np.any(delay < 0) or np.any(decisions < 0)):
        raise ValueError("Invalid decision frames or per-link pilot clock")
    cutoff = decisions.astype(np.int64)[..., None, None] - delay.astype(np.int64)
    period = period.astype(np.int64)
    return np.where(cutoff < 0, -1, cutoff // period * period)
