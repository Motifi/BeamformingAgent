"""Causal development forecasts for common phase, four-port direction and receive power."""
import json

import numpy as np

from d2d_beamforming.simulation import ROOT
from scripts.audit_temporal_csi import phase_prediction

from .audit import reference_beams
from .baseline_predictor import forecasts
from .data import PROTOCOL, PROTOCOL_ID, history, load_routes


def errors(estimate, truth, beam, noise):
    mask = ~np.eye(8, dtype=bool)
    observed, target = estimate[:, mask], truth[:, mask]
    pred_energy, energy = (np.abs(observed)**2).sum(-1), (np.abs(target)**2).sum(-1)
    inner_sq = abs((observed.conj() * target).sum(-1))**2
    overlap = np.divide(inner_sq, pred_energy * energy, out=np.zeros_like(inner_sq),
                        where=(pred_energy > 0) & (energy > 0))
    chord = np.clip(1 - overlap, 0., 1.)

    def interference(h):
        power = abs(np.einsum("frjp,fjp->frj", h, beam))**2
        return np.sum(np.where(mask, power, 0.), axis=-1) + noise

    ratio_db = 10 * np.log10(interference(estimate) / interference(truth))
    return dict(
        complex_nmse=float((abs(observed - target)**2).sum() / energy.sum()),
        cross_gram_nmse=float(np.maximum(0., pred_energy**2 + energy**2 - 2 * inner_sq).sum() / (energy**2).sum()),
        direction_loss=float(chord[energy > 0].mean()),
        energy_weighted_direction_loss=float((energy * chord).sum() / energy.sum()),
        interference_plus_noise_db_mae=float(abs(ratio_db).mean()),
    )


def run():
    beams = reference_beams()
    routes = []
    for route in load_routes("dev"):
        per_route = {}
        truth = route.h[route.frames].astype(np.complex128)
        beam = np.stack([beams[route.map_id, route.route_id, f - 1] for f in route.frames])
        for k in PROTOCOL["initial_history_lengths"]:
            x = np.stack([history(route.h, f, k) for f in route.frames]).astype(np.complex128)
            if k == 1:
                methods = {"hold_k1": x[:, -1]}
            else:
                methods = {f"phase_k{k}": phase_prediction(x),
                           f"ar2_k{k}": forecasts(x, 2, .001)}
                if k > 4:
                    methods[f"ar{k//2}_k{k}"] = forecasts(x, k//2, .001)
            for method, pred in methods.items():
                per_route[method] = errors(pred, truth, beam, route.noise_w)
                if method.startswith("phase"):
                    for metric in ("cross_gram_nmse", "direction_loss", "interference_plus_noise_db_mae"):
                        np.testing.assert_allclose(per_route[method][metric], per_route["hold_k1"][metric], atol=1e-8)
        routes.append((route.map_id, route.route_id, per_route))
    maps = {}
    for m in sorted({m for m, _, _ in routes}):
        rows = [values for map_id, _, values in routes if map_id == m]
        maps[m] = {method: {metric: float(np.mean([x[method][metric] for x in rows]))
                            for metric in row} for method, row in rows[0].items()}
    means = {method: {metric: float(np.mean([v[method][metric] for v in maps.values()]))
                      for metric in row} for method, row in next(iter(maps.values())).items()}
    return dict(protocol_id=PROTOCOL_ID, maps=len(maps), routes=len(routes), frames=624, mean=means,
                by_map=maps, ar_ridge_relative=.001,
                predictors="All AR coefficients fit within each link's K-frame input and shared across its four ports. "
                           "Fixed AR(2) isolates increasing the estimation window. AR(K/2) also increases order. "
                           "Phase uses the unit phasor of the pooled consecutive row inner products.",
                definitions="Metrics computed within route, then averaged equally across routes within map and maps. "
                            "Cross-links only. Complex NMSE divides total squared error by total target energy. "
                            "Gram NMSE uses the unconstrained h^Hh and a ratio of squared Frobenius norms. "
                            "Direction loss is squared chordal distance 1-|<h,p>|²/(||h||²||p||²) "
                            "averaged across all nonzero targets (unit loss for a zero forecast). Its weighted "
                            "variant weights by target row energy. Predictive interference MAE uses "
                            "10log10((I_pred+noise)/(I_true+noise)) and the same previously solved H[f-1] "
                            "beam for every forecast, averaged over frames and receivers.")


if __name__ == "__main__":
    result = run()
    destination = ROOT / "results/history-v1/spatial-diagnostic.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["mean"], indent=2))
