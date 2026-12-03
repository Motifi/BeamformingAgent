"""Audit all train/dev windows and re-score the two archived diagnostic references."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_beamforming.sync_csi import sync_history
from scripts.score_sync_csi_references import ARCHIVE, ARCHIVE_SHA256, score_references

from .data import HISTORY_LENGTHS, PROTOCOL, PROTOCOL_ID, history, load_routes


DESTINATION = ROOT / "results/history-v1/interface-audit.json"


def reference_beams():
    """Read the development WMMSE beam archive by its design frame."""
    if file_digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Unrecognized development source-frame beam archive")
    result = {}
    with np.load(ARCHIVE, allow_pickle=False) as data:
        for m, r, f, w in zip(data["map"], data["route"], data["source_frame"], data["beams"], strict=True):
            np.testing.assert_array_equal(result.setdefault((m, r, f), w), w)
    return result


def audit_windows(split):
    """Check each K, including data availability for the conditional K=24."""
    routes = load_routes(split)
    count = 0
    for route in routes:
        for frame in route.frames:
            for k in HISTORY_LENGTHS:
                observed = history(route.h, frame, k)
                # Prefix-only caller has no memory containing send-frame truth.
                prefix = route.h[:frame].copy()
                np.testing.assert_array_equal(history(prefix, frame, k), observed)
                np.testing.assert_array_equal(observed, route.h[frame-k:frame])
                if observed.base is not None or observed.flags.writeable:
                    raise AssertionError("History has an alias to offline recording or is writable")
                if k in (1, 4):
                    arm = "main" if k == 4 else "one_snapshot_control"
                    np.testing.assert_array_equal(observed, sync_history(route.h, frame, arm=arm))
            count += 1
    return dict(maps=len({r.map_id for r in routes}), routes=len(routes),
                send_frames_per_K=count, first_send_frame=int(routes[0].frames[0]),
                last_send_frame=int(routes[0].frames[-1]), K_values_checked=list(HISTORY_LENGTHS))


def audit_inference(predict, route, frame, k):
    """Exercise actual pack-to-beam inference with full, prefix and corrupted recordings.

    predict(history, weights, noise_w) must return a physical NumPy W[8,4].
    """
    h, f = route.h, int(frame)
    test_channel = h.copy()
    test_channel[f:] = np.nan + 1j * np.nan
    test_channel[:f-k] = np.nan + 1j * np.nan
    beam = predict(history(h, f, k), route.weights, route.noise_w)
    for recording in (h[:f].copy(), test_channel):
        replay = predict(history(recording, f, k), route.weights, route.noise_w)
        np.testing.assert_array_equal(replay, beam)
    _, scores, power = score_physical(h[f:f+1], np.asarray(beam)[None], route.weights, route.noise_w)
    return dict(map_id=route.map_id, route_id=route.route_id, send_frame=f, K=k,
                full_prefix_corrupt_identical=True, min_tx_w=float(power.min()),
                max_tx_w=float(power.max()), frame_wsr=float(scores[0]))


def run():
    panels = {split: audit_windows(split) for split in ("train", "dev")}
    references = score_references()
    if panels["dev"]["send_frames_per_K"] != references["scored_frames"]:
        raise AssertionError("The two reference arms used different coverage than the variable-K panel")
    for name, rounded in (("previous_snapshot_wmmse", 25.785), ("current_snapshot_wmmse", 47.831)):
        if abs(references["methods"][name]["mean_wsr_bit_s_hz"] - rounded) >= 0.0005:
            raise AssertionError(f"{name} no longer reproduces the archived development reference")
    return dict(protocol_id=PROTOCOL_ID, panels=panels, prediction_seconds=PROTOCOL["prediction_seconds"],
                observations="All five raw history lengths checked on every train and dev send frame. K=24 data availability only.",
                reference_source="Previously solved WMMSE beams, verified by source frame and re-scored on true H[f].",
                archive_sha256=references["archive_sha256"],
                split_manifest_sha256=file_digest(ROOT / PROTOCOL["splits"]),
                references=references["methods"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.write_results:
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=DESTINATION.parent, mode="w", encoding="utf-8", delete=False) as tmp:
            json.dump(result, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        Path(tmp.name).replace(DESTINATION)
    print(result["panels"])
    print({name: row["mean_wsr_bit_s_hz"] for name, row in result["references"].items()})


if __name__ == "__main__":
    main()
