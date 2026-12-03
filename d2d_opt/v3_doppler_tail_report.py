"""Rescore issued beams on development and compare with the ceiling of the 402 frozen candidates."""
import argparse
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_doppler_tail import EXTENDED, OUT


def read(path):
    return json.loads(path.read_bytes())


def average_maps(runs):
    return {key: float(np.mean([run[key] for run in runs])) for key in runs[0]}


def run(terminal):
    marks = [step for step in (1024, 2048, 4096, 8192) if step <= terminal]
    routes = load_routes('dev')
    ids = np.array([(r.map_id, r.route_id, f) for r in routes for f in r.frames])
    truth = np.concatenate([r.h[r.frames] for r in routes])
    weights = np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise = np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    maps = {step: [] for step in marks}
    data = {step: [] for step in marks[1:]}
    scenario_policy, oracle, shortlist = [], [], []
    hashes = {}
    for seed in (0,1,2):
        scenarios = ROOT / f'results/optimization-v3/scenarios/seed-{seed}'
        s = read(scenarios/'summary.json')
        if s['full_count'] != 402 or s['shortlist'] != 54 or s['frames'] != len(ids) or s['seed'] != seed:
            raise ValueError('Scenario candidate library differs')
        oracle.append(s['rows']['all-upper']['map_wsr'])
        shortlist.append(s['rows']['shortlist-upper']['map_wsr'])
        hashes[(scenarios/'summary.json').relative_to(ROOT).as_posix()] = file_digest(scenarios/'summary.json')
        for label in [*marks, 'mixed']:
            if label == 'mixed':
                path = scenarios/'mixed.npz'
            else:
                folder = EXTENDED if label == 1024 else OUT
                path = folder / f'seed-{seed}/winner-{label}.npz'
            digest = file_digest(path)
            hashes[path.relative_to(ROOT).as_posix()] = digest
            with np.load(path) as z:
                np.testing.assert_array_equal(ids, np.column_stack([z[k] for k in ('map_id','route','frame')]))
                real = score_physical(truth, z['beam'], weights, noise)[1]
                np.testing.assert_allclose(real,z['wsr'],rtol=1e-10,atol=2e-6)
            score = aggregate(ids[:,0], ids[:,1], real)['map_wsr']
            if label == 'mixed':
                scenario_policy.append(score)
            else:
                maps[label].append(score)
                if label > 1024:
                    receipt = read(path.with_suffix('.json'))
                    if receipt['output_sha256'] != digest:
                        raise ValueError('Physical beam archive differs from receipt')
                    data[label].append({k:receipt[k] for k in ('mean_conditional_gain','max_conditional_gain',
                        'min_conditional_gain','wall_seconds','work_seconds','max_abs_conditional_restart_discrepancy')})
    means = {step:average_maps(rows) for step,rows in maps.items()}
    absolute = {step:float(np.mean(list(m.values()))) for step,m in means.items()}
    selected = max(absolute, key=absolute.get)
    upper = float(np.mean(list(average_maps(oracle).values())))
    threshold = {key:1.03*value for key,value in means[selected].items()}
    result = dict(panel='development', seeds=[0,1,2], frames=len(ids), steps=marks,
        absolute=absolute, seed_map_scores=maps, selected_budget=selected, absolute_target=1.03*absolute[selected],
        increments={b:paired_maps(maps[b],means[a]) for a,b in zip(marks[:-1],marks[1:])},
        scenario_minus_control={b:paired_maps(scenario_policy,means[b]) for b in marks},
        oracle_absolute=upper, control_at_ceiling=upper/1.03, oracle_minus_target=paired_maps(oracle,threshold),
        shortlist_minus_target=paired_maps(shortlist,threshold), diagnostics=data, inputs_sha256=hashes,
        inference='50,000 whole-development-map resamples, averaged over routes within maps and over seeds within maps')
    write_json(OUT/f'paired-{terminal}.json',result)
    for module in ('v3_doppler_tail.py', 'v3_doppler_tail_report.py'):
        dest = OUT/'sources/d2d_opt'/module
        dest.parent.mkdir(parents=True,exist_ok=True)
        content = (Path(__file__).parent/module).read_bytes()
        if dest.exists() and dest.read_bytes()!=content:
            raise FileExistsError(dest)
        if not dest.exists():
            dest.write_bytes(content)
    print('absolute', absolute, 'best', selected, 'gain', result['scenario_minus_control'][selected]['difference'],
          'oracle_minus_target', result['oracle_minus_target']['difference'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--terminal', required=True, type=int, choices=(2048,4096,8192))
    run(p.parse_args().terminal)
