"""Paired whole-map inference for the variable-history study."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = json.loads((ROOT / 'protocol/history-study-v1.json').read_bytes())


def paired_maps(method_by_seed, baseline, strata=None):
    """Inputs use the same map keys. Every supplied seed receives equal weight."""
    if not method_by_seed or not baseline:
        raise ValueError('A comparator and at least one paired model are required')
    keys = sorted(baseline)
    if any(set(row) != set(keys) for row in method_by_seed):
        raise ValueError('Methods and seeds must cover identical maps')
    strata = dict.fromkeys(keys, 'dev') if strata is None else strata
    if set(strata) != set(keys):
        raise ValueError('Each map must belong to one stratum')
    model = np.mean([[row[key] for key in keys] for row in method_by_seed], axis=0)
    control = np.array([baseline[key] for key in keys], dtype=float)
    diff = model - control
    if not np.isfinite(diff).all() or control.mean() <= 0:
        raise ValueError('Invalid paired score')
    stats = STUDY['paired_statistics']
    rng = np.random.default_rng(stats['rng_numpy_pcg64_seed'])
    totals = np.zeros(stats['replicates'])
    for family in sorted(set(strata.values())):
        vals = diff[[strata[key] == family for key in keys]]
        sampled = rng.choice(vals, size=(len(totals), len(vals)), replace=True)
        totals += sampled.sum(axis=1)
    return dict(model=float(model.mean()), baseline=float(control.mean()),
                gain_pct=float(100 * diff.mean() / control.mean()), difference=float(diff.mean()),
                ci95=np.percentile(totals / len(keys), [2.5, 97.5]).tolist(),
                paired_map_difference=dict(zip(keys, diff.tolist(), strict=True)),
                seed_means=[float(np.mean([row[key] for key in keys])) for row in method_by_seed])
