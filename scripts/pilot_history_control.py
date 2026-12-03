"""Pair strict one- and four-pilot decisions on the complete development panel.

Run from the project root: python -m scripts.pilot_history_control --write-results
Add --first-beam for the strict four-pilot tracking versus route-first comparison.
Raw channel and pilots use complex row channels [frame, Rx, Tx, port]. At f-1
each policy selects W[Tx, port] at 1e-4 W per transmitter for the send frame f.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from d2d_beamforming.compare_dev import aggregate, direct_mrt
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, panel
from d2d_horizon.panel import RouteView, load_truth, observation_window
from results.inkling.diagnostics.analyze_pilot_spatial_information import refine, select_beams


def decisions(view, frames, k):
    # The strict window only indexes delivered samples. The policies receive no labels.
    rows = np.stack([observation_window(view, int(f), lead=1, k=k).rows for f in frames])
    ids = np.arange(8)
    direct = rows[:, ids, ids]
    direct_gram = direct.conj().swapaxes(-1, -2) @ direct / k
    directions = np.linalg.eigh(direct_gram)[1][..., -1]

    decay = 0.75 ** np.arange(k)
    gram = np.einsum("k,frjka,frjkb->frjab", decay / decay.sum(), rows.conj(), rows,
                     optimize=True) * (TX_POWER / view.noise_w)
    initial, _ = select_beams(gram, view.weights)
    joint = refine(gram, view.weights, initial)[20]
    return {"direct_spatial_mrt": np.sqrt(TX_POWER) * directions,
            "joint_gram_refine20": np.sqrt(TX_POWER) * joint}


def compare():
    cohort = panel("dev")
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    entries = cohort.verified_entries()
    routes = {}
    for m, r, path in entries:
        view = RouteView.load(path)
        if (view.map_id, view.route) != (m, r):
            raise ValueError(f"Unexpected route identity for {path}")
        beams = {k: decisions(view, frames, k) for k in (1, 4)}
        reference_mrt = direct_mrt(view, frames)
        channel = load_truth(path)[frames]
        for k, methods in beams.items():
            for name, beam in methods.items():
                _, wsr, _ = score_physical(channel, beam, view.weights, view.noise_w)
                routes.setdefault(name, {}).setdefault(k, {})[(m, r)] = float(wsr.mean())
                if name == "direct_spatial_mrt" and k == 1:
                    _, reference, _ = score_physical(channel, reference_mrt, view.weights, view.noise_w)
                    np.testing.assert_allclose(wsr, reference, rtol=1e-6, atol=1e-6)
    results = {}
    for name, by_k in routes.items():
        paired = {key: value - by_k[1][key] for key, value in by_k[4].items()}
        results[name] = {"k1": aggregate(by_k[1]), "k4": aggregate(by_k[4]),
                         "k4_minus_k1": aggregate(paired)}
    return dict(panel_id=cohort.id, maps=len({m for m, _, _ in entries}), routes=len(entries),
                frames=cohort.scored_frames, first_send=cohort.first_frame,
                last_send=cohort.last_frame, decision_lead_frames=1, delivery="ideal",
                direct_policy="Principal eigenvector of equally weighted direct-link pilot outer products.",
                joint_policy="All-link pilot outer products with decay 0.75, identical subset initialization and 20 updates.",
                methods=results)


def compare_first_beam():
    """Compare each policy to its own first send beam on the same true channels."""
    cohort = panel("dev")
    entries = cohort.verified_entries()
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    check_indices = [0, len(frames) // 2, len(frames) - 1]
    route_stats, frame_gains = {}, {}
    for route_index, (m, r, path) in enumerate(entries):
        view = RouteView.load(path)
        if (view.map_id, view.route) != (m, r):
            raise ValueError(f"Unexpected route identity for {path}")
        methods = decisions(view, frames, k=4)
        if route_index == 0:
            for i in check_indices:
                for name, single in decisions(view, frames[i:i+1], k=4).items():
                    same_frame = methods[name][i]
                    phase = np.angle((single[0].conj() * same_frame).sum(axis=-1))
                    np.testing.assert_allclose(single[0] * np.exp(1j * phase)[:, None], same_frame,
                                               atol=2e-8, rtol=2e-6)
        h = load_truth(path)[frames]
        for name, beam in methods.items():
            updated = score_physical(h, beam, view.weights, view.noise_w)[1]
            reused = np.broadcast_to(beam[0], beam.shape)
            fixed = score_physical(h, reused, view.weights, view.noise_w)[1]
            np.testing.assert_equal(updated[0], fixed[0])
            gain = updated - fixed
            scores = route_stats.setdefault(name, {})
            for key, sequence in (("updated", updated), ("route_first", fixed), ("gain", gain)):
                scores.setdefault(key, {})[(m, r)] = float(sequence.mean())
            frame_gains.setdefault(name, []).append(gain)
    methods = {}
    # The registered dev panel has equal route counts and identical send windows across maps.
    for name, scores in route_stats.items():
        methods[name] = {key: aggregate(values) for key, values in scores.items()}
        methods[name]["gain_by_send_frame"] = np.mean(frame_gains[name], axis=0).tolist()
    first, last = cohort.first_frame, cohort.last_frame
    checked_frames = ",".join(str(frames[i]) for i in check_indices)
    return dict(panel_id=cohort.id, maps=len({m for m, _, _ in entries}), routes=len(entries),
                scored_frames=cohort.scored_frames, first_send=first, last_send=last,
                decision_lead_frames=1, strict_delivered_pilots=4, delivery="ideal", per_tx_power_w=TX_POWER,
                comparison=f"Compare each policy's own beam for send frame {first}, reused on frames {first}..{last}, "
                           "with its updated beam. True send-channel used only in scoring. Equal routes within map "
                           f"and equal maps. Temporal sequence lists these {len(frames)} send frames in order.",
                independent_vs_batch_check=f"Send frames {checked_frames} on the first route, both policies, "
                                           "equal up to Tx phases.", methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    parser.add_argument("--first-beam", action="store_true", help="Compare strict four-pilot tracking to route-first reuse")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = compare_first_beam() if args.first_beam else compare()
    for name, method in result["methods"].items():
        print(name, {key: scores["mean_wsr_bit_s_hz"] for key, scores in method.items()
                     if isinstance(scores, dict)})
        print("paired map differences", method["gain" if args.first_beam else "k4_minus_k1"]["map_wsr"])
    if args.write_results:
        filename = "pilot-first-beam-control.json" if args.first_beam else "pilot-history-control.json"
        dest = ROOT / "results/simulation" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(dir=dest.parent, suffix=".tmp", mode="w", encoding="utf-8",
                                    delete=False)
        tmp = Path(stream.name)
        try:
            with stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
