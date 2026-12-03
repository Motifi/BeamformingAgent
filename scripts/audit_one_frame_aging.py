"""Attribute the 12 ms aging loss on the registered 512-frame development diagnostic.

Run from the project root with python -m scripts.audit_one_frame_aging [--write-results].
For each target f, hold the beam designed on H[f-1] fixed. Evaluate its desired and
interference powers on H[f-1] and H[f]. Mixed terms are offline diagnostics only.
"""
import argparse
import json

import numpy as np

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import ROOT, data_path, file_digest, panel


BEAMS = ROOT / "results/horizon/wmmse/aging/frames.npz"
DESTINATION = ROOT / "results/horizon/one-frame-aging.json"
FRAMES = np.arange(32, 64)
DIAGONAL = np.eye(8, dtype=bool)


def powers(channel, beam):
    received = np.abs(np.einsum("frjp,fjp->frj", channel, beam)) ** 2
    signal = received[:, DIAGONAL].copy()
    received[:, DIAGONAL] = 0
    return signal, received.sum(axis=2)


def audit():
    cohort = panel("dev")
    entries = cohort.verified_entries()
    route_scores = {}
    direction = {"direct": [], "cross": []}
    speeds = []
    with np.load(BEAMS, allow_pickle=False) as archive:
        beams = {k: archive[k] for k in archive.files}
    for m, r, path in entries:
        indices = np.flatnonzero((beams["map"] == m) & (beams["route"] == r) & (beams["k"] == 1))
        indices = indices[np.argsort(beams["target_frame"][indices])]
        np.testing.assert_array_equal(beams["target_frame"][indices], FRAMES)
        np.testing.assert_array_equal(beams["source_frame"][indices], FRAMES - 1)
        beam = beams["beams"][indices].astype(np.complex128)
        with np.load(data_path(ROOT / path), allow_pickle=False) as raw:
            h = raw["h"].astype(np.complex128)
            weights, noise = raw["weights"], float(raw["noise_w"])
            rx, clock = raw["rx"], raw["time"]
        old, new = h[FRAMES - 1], h[FRAMES]
        signal_old, interference_old = powers(old, beam)
        signal_new, interference_new = powers(new, beam)
        for name, signal, interference in (
            ("previous_signal_previous_interference", signal_old, interference_old),
            ("target_signal_previous_interference", signal_new, interference_old),
            ("previous_signal_target_interference", signal_old, interference_new),
            ("target_signal_target_interference", signal_new, interference_new),
        ):
            rates = (weights * np.log2(1 + signal / (noise + interference))).sum(axis=1)
            route_scores.setdefault(name, {})[m, r] = float(rates.mean())
            if name == "target_signal_target_interference":
                np.testing.assert_allclose(rates, beams["wsr"][indices], rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(rates, score_physical(new, beam, weights, noise)[1])

        product = (old.conj() * new).sum(axis=-1)
        norm_product = (np.abs(old)**2).sum(axis=-1) * (np.abs(new)**2).sum(axis=-1)
        for name, mask in (("direct", DIAGONAL), ("cross", ~DIAGONAL)):
            valid = mask & (norm_product > 0)
            direction[name].append(np.abs(product[valid])**2 / norm_product[valid])
        dt = clock[FRAMES] - clock[FRAMES - 1]
        np.testing.assert_allclose(dt, 0.012)
        speeds.append(np.linalg.norm(rx[FRAMES] - rx[FRAMES - 1], axis=-1) / dt[:, None])

    return {
        "panel_id": cohort.id,
        "send_frame_range_inclusive": [int(FRAMES[0]), int(FRAMES[-1])],
        "maps": len({m for m, _, _ in entries}), "routes": len(entries),
        "frames": len(entries) * len(FRAMES), "frame_seconds": 0.012,
        "power_per_tx_w": 0.0001, "delivery": "ideal",
        "beam_source": BEAMS.relative_to(ROOT).as_posix(), "beam_sha256": file_digest(BEAMS),
        "raw_channel_sha256_verified": dict(zip((p for _, _, p in entries), cohort.channel_hashes, strict=True)),
        "checks": "Verified registered raw file hashes, beam source/target frame alignment, "
                  "per-Tx power, timestamp spacing, and per-frame WSR versus archived physical scores.",
        "definition": "Hold the WMMSE beam designed on synchronous noise-free H[f-1] unchanged "
                      "in all four evaluations. A mixed signal/interference row is diagnostic only. "
                      "Average frames within route, then routes within map, then maps equally.",
        "mean_wsr_bit_s_hz": {k: mean_wsr_by_map(v) for k, v in route_scores.items()},
        "direction_definition": "Squared Hermitian inner product of unit channel rows at f-1 and f, "
                                "pooled over pairs with both norms nonzero. Independent of common phase.",
        "squared_direction_overlap": {
            name: {"median": float(np.median(np.concatenate(values))),
                   "valid_pairs": sum(len(x) for x in values)}
            for name, values in direction.items()
        },
        "median_rx_speed_m_s": float(np.median(np.concatenate(speeds))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    output = audit()
    if args.write_results:
        temporary = DESTINATION.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(DESTINATION)
    print(json.dumps(output["mean_wsr_bit_s_hz"], indent=2))
