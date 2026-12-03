"""Development-only decomposition of interference aging with identical physical beams."""
import json

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from scripts.audit_temporal_csi import phase_prediction
from scripts.score_sync_csi_references import ARCHIVE, ARCHIVE_SHA256

from .data import PROTOCOL_ID, history, load_routes


def magnitude_on_direction(source, direction):
    """If direction is zero, use the source direction so link birth is a gain change."""
    source_norm = np.linalg.norm(source, axis=-1, keepdims=True)
    dir_norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    return np.where(dir_norm > 0, direction * source_norm / np.maximum(dir_norm, 1e-100), source)


def evaluate():
    if file_digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError('Unexpected source beam archive')
    with np.load(ARCHIVE, allow_pickle=False) as data:
        beams = {}
        for m, r, f, beam in zip(data['map'], data['route'], data['source_frame'], data['beams'], strict=True):
            np.testing.assert_array_equal(beams.setdefault((m, r, f), beam), beam)
    mask = ~np.eye(8, dtype=bool)
    routes = []
    for route in load_routes('dev'):
        windows = np.stack([history(route.h, f, 4) for f in route.frames]).astype(np.complex128)
        old = windows[:, -1]
        phase = phase_prediction(windows)
        truth = route.h[route.frames].astype(np.complex128)
        w = np.stack([beams[route.map_id, route.route_id, f - 1] for f in route.frames])

        def score(h):
            return score_physical(h, w, route.weights, route.noise_w)[1]

        def cross_only(h):
            return np.where(mask[None, :, :, None], h, truth)

        true_wsr = score(truth)
        old_wsr = score(old)
        np.testing.assert_allclose(score(phase), old_wsr, atol=1e-10, rtol=1e-11)
        true_energy = np.linalg.norm(truth[:, mask]) ** 2
        direction = magnitude_on_direction(old, truth)
        magnitude = magnitude_on_direction(truth, old)
        routes.append(dict(map_id=route.map_id, route=route.route_id,
                           true_send=float(true_wsr.mean()), previous_all=float(old_wsr.mean()),
                           previous_cross=float(score(cross_only(old)).mean()),
                           true_cross_direction_previous_gain=float(score(cross_only(direction)).mean()),
                           true_cross_gain_previous_direction=float(score(cross_only(magnitude)).mean()),
                           cross_nmse_hold=float(np.linalg.norm((old-truth)[:, mask])**2 / true_energy),
                           cross_nmse_phase=float(np.linalg.norm((phase-truth)[:, mask])**2 / true_energy)))
    maps = {}
    fields = set(routes[0]) - {'map_id', 'route'}
    for m in sorted({row['map_id'] for row in routes}):
        maps[m] = {key: float(np.mean([row[key] for row in routes if row['map_id'] == m])) for key in sorted(fields)}
    mean = {key: float(np.mean([row[key] for row in maps.values()])) for key in sorted(fields)}
    return dict(protocol_id=PROTOCOL_ID, frames=624, k=4, mean=mean, by_map=maps, by_route=routes,
                beam='Fixed WMMSE from H[f-1]. For the cross-link interventions the direct links always use H[f].',
                zero_rule='If the direction is undefined use that of the nonzero snapshot. Link birth/death enters the gain change.',
                nmse='Within each route pool all cross-link error energies / pooled truth energy; equal routes, then equal maps.',
                phase_control='One unit complex scalar per link estimated from past inner products. Verified old-channel per-frame WSR invariant at atol=1e-10.')


if __name__ == '__main__':
    result = evaluate()
    path = ROOT / 'results/history-v1/mechanism.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result['mean'], indent=2))
