"""Check temporal predictability of the registered development CSI without model fitting."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from d2d_beamforming.metrics import mean_wsr_by_map
from d2d_beamforming.simulation import ROOT, data_path, panel
from d2d_beamforming.sync_csi import PROTOCOL, sync_history


DESTINATION = ROOT / "results/simulation/csi-temporal-predictability.json"
LINKS = {"direct": np.eye(8, dtype=bool), "cross": ~np.eye(8, dtype=bool)}
LAGS = (1, 4, 12)


def phase_prediction(history):
    """Estimate one constant common phase step per link from its past three increments."""
    cross_products = (history[:, :-1].conj() * history[:, 1:]).sum(axis=(1, -1))
    amplitude = np.abs(cross_products)
    factor = np.divide(cross_products, amplitude, out=np.ones_like(cross_products), where=amplitude > 0)
    return history[:, -1] * factor[..., None]


def summarize(values):
    pooled = np.concatenate(values)
    p10, median, p90 = np.percentile(pooled, (10, 50, 90))
    return dict(pairs=len(pooled), p10=float(p10), median=float(median), p90=float(p90))


def audit():
    cohort = panel("dev")
    frames = np.arange(cohort.first_frame, cohort.last_frame + 1)
    errors = {group: {} for group in LINKS}
    position_errors = []
    temporal = {lag: {group: {"squared_direction_overlap": [], "absolute_gain_change_db": []}
                      for group in LINKS} for lag in LAGS}
    for m, r, route in cohort.verified_entries():
        with np.load(data_path(ROOT / route), allow_pickle=False) as archive:
            h = archive["h"].astype(np.complex128)
            rx = archive["rx"].astype(np.float64)
            np.testing.assert_allclose(np.diff(archive["time"]), PROTOCOL["frame_seconds"], atol=1e-8, rtol=0)
        # This position-only calculation is separate from both CSI predictors.
        predicted_rx = rx[frames - 1] + (rx[frames - 1] - rx[frames - 2])
        position_errors.append(np.linalg.norm(predicted_rx - rx[frames], axis=-1).ravel())
        history = np.stack([sync_history(h[:f], f) for f in frames])
        latest = history[:, -1]
        pred = phase_prediction(history)
        old_gram = latest[..., :, None].conj() * latest[..., None, :]
        predicted_gram = pred[..., :, None].conj() * pred[..., None, :]
        np.testing.assert_allclose(predicted_gram, old_gram, rtol=1e-12, atol=0)
        truth = h[frames]
        energy = (np.abs(truth)**2).sum(axis=-1)
        for group, mask in LINKS.items():
            denominator = energy[:, mask].sum()
            for method, estimate in (("one_snapshot_hold", latest), ("four_snapshot_phase", pred)):
                error_energy = (np.abs(estimate[:, mask] - truth[:, mask])**2).sum()
                errors[group].setdefault(method, {})[m, r] = float(error_energy / denominator)
        for lag, groups in temporal.items():
            old = h[frames - lag]
            old_energy = (np.abs(old)**2).sum(axis=-1)
            product = (old.conj() * truth).sum(axis=-1)
            for group, mask in LINKS.items():
                valid = (energy > 0) & (old_energy > 0) & mask
                overlap = np.abs(product[valid])**2 / (old_energy[valid] * energy[valid])
                gain_change = 10 * np.log10(energy[valid] / old_energy[valid])
                groups[group]["squared_direction_overlap"].append(overlap)
                groups[group]["absolute_gain_change_db"].append(np.abs(gain_change))
    forecasts = {}
    for group, by_method in errors.items():
        forecasts[group] = {}
        for method, scores in by_method.items():
            maps = sorted({m for m, _ in scores})
            on_map = {m: float(np.mean([v for (map_id, _), v in scores.items() if map_id == m]))
                      for m in maps}
            forecasts[group][method] = dict(mean_nmse=mean_wsr_by_map(scores), map_nmse=on_map)
    by_lag = {
        lag: {group: {metric: summarize(values) for metric, values in metrics.items()}
              for group, metrics in groups.items()}
        for lag, groups in temporal.items()
    }
    position = np.concatenate(position_errors)
    return dict(protocol=PROTOCOL["id"], source="registered development CSI h[frame,rx,tx,port]",
                channel_sha256_verified=dict(zip((p for _, _, p in cohort.entries), cohort.channel_hashes, strict=True)),
                maps=len({m for m, _, _ in cohort.entries}), routes=len(cohort.entries),
                send_frames=[int(frames[0]), int(frames[-1])], frames=cohort.scored_frames,
                nmse_definition="Per route and link group, sum complex prediction error energy over all target "
                                "frames, links and ports, divided by total true energy (zero links included). "
                                "Average routes per map and maps equally. Zero prediction would give 1.",
                phase_model="One unit phasor per link from the sum of consecutive four-port Hermitian "
                            "products over its four past snapshots; multiply the latest row by this phasor. "
                            "Use unity for a zero sum. This forecast changes only common phase, leaving its "
                            "spatial Gram and beam receive powers identical to the one-snapshot hold.",
                temporal_definition="Pool pairs with nonzero norms at both ends, independently for direct and "
                                    "cross links. Report percentiles of the squared inner product of unit "
                                    "channel rows and absolute dB change in row energy. Lags in frames of "
                                    "12 ms; longer lags describe the same trajectories and are not an "
                                    "independent realization or model inputs.",
                complex_channel_nmse=forecasts, temporal_lag_statistics=by_lag,
                position_only_check=dict(
                    definition="Separate counterfactual with exact past positions: extrapolate the latest "
                               "displacement for one step. No positions enter the CSI predictors.",
                    observations=position.size, median_error_m=float(np.median(position)),
                    max_error_m=float(position.max())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.write_results:
        with NamedTemporaryFile(dir=DESTINATION.parent, mode="w", encoding="utf-8",
                                suffix=".tmp", delete=False) as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        Path(stream.name).replace(DESTINATION)
    for group, methods in result["complex_channel_nmse"].items():
        print(group, {key: values["mean_nmse"] for key, values in methods.items()})
