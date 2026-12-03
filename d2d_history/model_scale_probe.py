"""Test the sensitivity of a single leakage solve to cross-link scale at a fixed direction."""
import json

import numpy as np

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER
from .data import PROTOCOL_ID, load_routes


def probe():
    scores, link_snr = {}, []
    slots = np.arange(8)
    for route in load_routes("dev"):
        f = route.frames
        previous = route.h[f - 1].astype(np.complex128)
        norm = np.linalg.norm(previous, axis=-1)
        unit = previous / np.maximum(norm[..., None], 1e-30)
        grams = unit.conj()[..., :, None] * unit[..., None, :]
        z = norm ** 2 * TX_POWER / route.noise_w
        z[:, slots, slots] = 0
        link_snr.extend(z[z > 0].tolist())
        direct = previous[:, slots, slots].conj()
        options = {
            "mrt": np.zeros_like(z),
            "unit_weight_per_nonzero_cross_link": (z > 0).astype(float),
            "physical_snr": z,
            "clip_each_snr_at_20": np.minimum(z, 20),
            "preserve_relative_scale_limit_max_20": z * np.minimum(1, 20 / np.maximum(z.max(1, keepdims=True), 1e-30)),
        }
        for name, scale in options.items():
            matrix = np.eye(4) + (scale[..., None, None] * grams).sum(1)
            w = np.linalg.solve(matrix, direct[..., None])[..., 0]
            magnitude = np.linalg.norm(w, axis=-1, keepdims=True)
            fallback = np.zeros_like(w)
            fallback[..., 0] = 1
            w = np.sqrt(TX_POWER) * np.where(magnitude > 0, w / np.maximum(magnitude, 1e-30), fallback)
            wsr = score_physical(route.h[f], w, route.weights, route.noise_w)[1]
            scores.setdefault(name, {})[route.map_id, route.route_id] = float(wsr.mean())
    return dict(protocol=PROTOCOL_ID, K=1, frames=624,
                equation="A=I+sum_{r!=j} c_rj unit_gram(H[f-1,r,j]); d=conj(H[f-1,j,j]); w=normalized A^-1 d",
                interpretation="Sensitivity of a fixed one-shot leakage policy. The cap 20 equals scale_max/lambda_min for unit receiver prices. It is not a bound on learned beams or on WMMSE.",
                nonzero_cross_link_snrs=dict(count=len(link_snr), p50=float(np.median(link_snr)),
                    p95=float(np.percentile(link_snr, 95)), fraction_above_20=float(np.mean(np.asarray(link_snr) > 20))),
                results={arm: dict(wsr=mean_wsr_by_map(rows), map_wsr={
                    str(m): float(np.mean([s for (i, _), s in rows.items() if i == m]))
                    for m in sorted({m for m, _ in rows})}) for arm, rows in scores.items()})


if __name__ == "__main__":
    result = probe()
    path = ROOT / "results/history-v1/solver-scale-probe.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["nonzero_cross_link_snrs"])
    print({arm: row["wsr"] for arm, row in result["results"].items()})
