"""Rescore the two synchronous single-snapshot references on all development frames."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from d2d_beamforming.compare_dev import aggregate
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, data_path, file_digest, panel
from d2d_beamforming.sync_csi import PROTOCOL
from d2d_horizon.panel import AGING_OFFSETS, SEND_FRAMES


ARCHIVE = ROOT / "results/horizon/wmmse/aging/frames.npz"
ARCHIVE_SHA256 = "8ca3e59e5f59901b45613f6214e02be49295750bd86f6cf7cab815e5385a3ea1"
DESTINATION = ROOT / "results/simulation/sync-reference-dev.json"
OFFSETS = {"previous_snapshot_wmmse": 1, "current_snapshot_wmmse": 0}


def score_references():
    cohort = panel("dev")
    spec = PROTOCOL["panels"]["dev"]
    if ((spec["first_frame"], spec["last_frame"]) != (cohort.first_frame, cohort.last_frame)
            or PROTOCOL["source_frame_offsets_in_time_order"]["one_snapshot_control"] != [-1]
            or PROTOCOL["frame_seconds"] != cohort.frame_seconds or PROTOCOL["tx_power_w"] != TX_POWER):
        raise ValueError("Synchronous reference frame or power convention changed")
    entries = cohort.verified_entries()
    if file_digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Unrecognized development WMMSE beam archive")
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        rows = {key: archive[key] for key in archive.files}
    if set(zip(rows["map"], rows["route"])) != {(m, r) for m, r, _ in entries}:
        raise ValueError("Beam archive and registered development routes differ")
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    required_sources = set(frames) | set(frames - 1)
    scores = {name: {} for name in OFFSETS}
    unique_sources = 0
    for m, r, path in entries:
        beam_by_source = {}
        select_route = (rows["map"] == m) & (rows["route"] == r)
        with np.load(data_path(ROOT / path), allow_pickle=False) as raw:
            if (int(raw["map_id"]), int(raw["route"])) != (m, r):
                raise ValueError(f"Route identity mismatch: {path}")
            channel, weights, noise = raw["h"], raw["weights"], float(raw["noise_w"])
        for k in AGING_OFFSETS:
            idx = np.flatnonzero(select_route & (rows["k"] == k))
            idx = idx[np.argsort(rows["target_frame"][idx])]
            np.testing.assert_array_equal(rows["target_frame"][idx], SEND_FRAMES)
            np.testing.assert_array_equal(rows["source_frame"][idx], SEND_FRAMES - k)
            stored = rows["beams"][idx]
            old_scores = score_physical(channel[SEND_FRAMES], stored, weights, noise)[1]
            np.testing.assert_allclose(old_scores, rows["wsr"][idx], atol=1e-9, rtol=1e-9)
            for source, beam in zip(SEND_FRAMES - k, stored, strict=True):
                previous = beam_by_source.setdefault(source, beam)
                np.testing.assert_array_equal(previous, beam)
        missing = sorted(required_sources - beam_by_source.keys())
        if missing:
            raise ValueError(f"Missing source frames on map {m}, route {r}: {missing}")
        unique_sources += len(beam_by_source)
        for name, k in OFFSETS.items():
            selected = np.stack([beam_by_source[f - k] for f in frames])
            wsr = score_physical(channel[frames], selected, weights, noise)[1]
            scores[name][m, r] = float(wsr.mean())
    methods = {name: dict(source_offset_frames=k, **aggregate(scores[name]))
               for name, k in OFFSETS.items()}
    return dict(
        protocol_id=PROTOCOL["id"], registered_data_panel=cohort.id, delivery="ideal",
        frame_seconds=cohort.frame_seconds,
        send_frame_range_inclusive=[cohort.first_frame, cohort.last_frame],
        maps=len({m for m, _, _ in entries}), routes=len(entries), scored_frames=cohort.scored_frames,
        tx_power_w=TX_POWER, unit="bit/s/Hz", observation="full synchronous noise-free complex H",
        selector="For send frame f take the archived WMMSE beam by (map, route, source=f-k).",
        interpretation={"previous_snapshot_wmmse": "K=1, H[f-1] with no prediction",
                        "current_snapshot_wmmse": "offline ideal reference with H[f] known at design",
                        "four_history_causal_wmmse": "not scored; no matching four-history posterior"},
        scoring="Raw H[frame,Rx,Tx,port], complex row convention. Use |H[f,r,j,:] @ W[j,:]|^2 "
                "for signal and interference, sum the weighted log2(1+SINR), then average over "
                "frames within route, routes within map, and maps equally.",
        archive=ARCHIVE.relative_to(ROOT).as_posix(), archive_sha256=ARCHIVE_SHA256,
        archive_method="d2d_horizon.wmmse.solve_source_frames",
        archive_records_verified=len(rows["wsr"]), unique_source_beams=unique_sources,
        raw_channel_sha256_verified={p: h for (_, _, p), h in zip(entries, cohort.channel_hashes, strict=True)},
        methods=methods)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    result = score_references()
    if args.write_results:
        with NamedTemporaryFile(dir=DESTINATION.parent, suffix=".tmp", mode="w",
                                encoding="utf-8", delete=False) as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        Path(file.name).replace(DESTINATION)
    print({name: method["mean_wsr_bit_s_hz"] for name, method in result["methods"].items()})
