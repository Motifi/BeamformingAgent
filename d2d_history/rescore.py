"""Recompute development scores from physical beams and registered raw CSI on F:."""
import csv
import json

import numpy as np

from d2d_beamforming.compare_dev import aggregate
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from .data import PROTOCOL_ID, load_routes


RESULTS = ROOT / 'results/history-v1'


def evaluate_beams(path, routes):
    with np.load(path, allow_pickle=False) as raw:
        if 'protocol_id' in raw and str(raw['protocol_id']) != PROTOCOL_ID:
            raise ValueError(f'Protocol mismatch in {path}')
        frames = raw['send_frame'] if 'send_frame' in raw else raw['frame']
        keys = list(zip(raw['map_id'], raw['route'], frames, strict=True))
        beams = raw['beam']
        stored = {name: raw[name] for name in ('wsr', 'first_wsr') if name in raw}
    expected = {(r.map_id, r.route_id, f) for r in routes for f in r.frames}
    if set(keys) != expected or len(keys) != len(expected) or len(beams) != len(expected):
        raise ValueError(f'Missing, repeated or foreign development frame in {path}')
    positions = {key: i for i, key in enumerate(keys)}
    stats = {'updated': {}, 'first': {}}
    for r in routes:
        idx = [positions[r.map_id, r.route_id, f] for f in r.frames]
        w = beams[idx]
        for name, candidate in [('updated', w), ('first', np.broadcast_to(w[0], w.shape))]:
            scores = score_physical(r.h[r.frames], candidate, r.weights, r.noise_w)[1]
            field = 'wsr' if name == 'updated' else 'first_wsr'
            if field in stored:
                np.testing.assert_allclose(scores, stored[field][idx], rtol=2e-5, atol=5e-5,
                                           err_msg=f'Stored score mismatch for {path}')
            stats[name][r.map_id, r.route_id] = float(scores.mean())
    return {key: aggregate(value) for key, value in stats.items()}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    routes = load_routes('dev')
    paths = sorted((RESULTS / 'model').glob('*/seed-*/frames.npz'))
    paths += sorted((RESULTS / 'baseline').glob('k*/dev-beams.npz'))
    if not paths:
        raise FileNotFoundError('No model or WMMSE development beams available')
    output, table = {}, []
    for path in paths:
        run = path.parent.relative_to(RESULTS).as_posix()
        result = evaluate_beams(path, routes)
        result['archive_sha256'] = file_digest(path)
        output[run] = result
        for map_id, updated in result['updated']['map_wsr'].items():
            first = result['first']['map_wsr'][map_id]
            table.append(dict(run=run, map_id=map_id, updated_wsr=updated, first_wsr=first,
                              updated_minus_first=updated-first))
    (RESULTS / 'dev-rescored.json').write_text(json.dumps(dict(protocol_id=PROTOCOL_ID,
        frames=624, runs=output), indent=2) + '\n', encoding='utf-8')
    write_csv(RESULTS / 'dev-maps-seeds.csv', table)
    print(f'{len(paths)} beam archives verified on all 624 frames')


if __name__ == '__main__':
    main()
