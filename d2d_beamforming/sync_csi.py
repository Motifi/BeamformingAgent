"""Causal observation boundary for mobile-d2d-sync-csi-v1, independent of the model."""
import json
from operator import index

import numpy as np

from .simulation import FRAME_SECONDS, ROOT, TX_POWER, data_path, panel


PROTOCOL = json.loads((ROOT / "protocol/sync-csi.json").read_bytes())


def sync_history(channel, send_frame, *, arm="main"):
    """Return only the permitted raw complex snapshots, oldest first, in original Rx/Tx order."""
    histories = PROTOCOL["source_frame_offsets_in_time_order"]
    if arm not in histories:
        raise ValueError(f"Unknown synchronous CSI arm: {arm}")
    f = index(send_frame)
    h = np.asarray(channel)
    if h.ndim != 4 or h.shape[1:] != (8, 8, 4) or not np.iscomplexobj(h):
        raise ValueError("Expected complex CSI [frame, rx=8, tx=8, port=4]")
    offsets = histories[arm]
    # A live caller can supply only the history ending at f-1.
    if f + offsets[0] < 0 or f > len(h):
        raise ValueError(f"Insufficient complete CSI history for send frame {f}")
    result = h[f + np.asarray(offsets)]
    result.setflags(write=False)
    return result


def audit_observations():
    """Check both windows for every registered training/development transmission."""
    results = {}
    for split in ("train", "dev"):
        cohort = panel(split)
        spec = PROTOCOL["panels"][split]
        if (spec["first_frame"], spec["last_frame"]) != (cohort.first_frame, cohort.last_frame):
            raise ValueError(f"Send-frame windows differ for {split}")
        entries = cohort.verified_entries()
        checked = 0
        for m, r, path in entries:
            with np.load(data_path(ROOT / path), allow_pickle=False) as raw:
                if (int(raw["map_id"]), int(raw["route"])) != (m, r):
                    raise ValueError(f"Unexpected route identity in {path}")
                h = raw["h"]
                if not np.isfinite(h).all():
                    raise ValueError(f"Nonfinite channel in {path}")
                np.testing.assert_allclose(np.diff(raw["time"]), FRAME_SECONDS, rtol=0, atol=1e-8)
                np.testing.assert_allclose(float(raw["power_w"]), TX_POWER, rtol=1e-7)
                for f in range(spec["first_frame"], spec["last_frame"] + 1):
                    main = sync_history(h, f)
                    control = sync_history(h, f, arm="one_snapshot_control")
                    np.testing.assert_array_equal(main, h[f-4:f])
                    np.testing.assert_array_equal(control, main[-1:])
                    checked += 1
        if checked != cohort.scored_frames:
            raise ValueError(f"Frame registration differs for {split}")
        results[split] = checked
    return results
