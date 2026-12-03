"""Launch the matched long-budget pair selected by complete three-seed AR screens."""
import json

import numpy as np
import torch

from .data import PROTOCOL_ID, load_routes
from .forecast_encoding import run
from .train import OUT, write_json


def main():
    results = []
    for k, aux in [(k,0) for k in (1,4,8,16,24)] + [(8,8)]:
        group = f'k{k:02d}-ar-frozen-aux{aux}-s512-b16'
        rows = [json.loads((OUT/group/f'seed-{s}/metrics.json').read_bytes()) for s in range(3)]
        if any(r['frames']!=624 or r['seed']!=s or r['protocol']!=PROTOCOL_ID for s,r in enumerate(rows)):
            raise ValueError(f'Incomplete candidate {group}')
        results.append(dict(k=k, auxiliary=aux, mean=float(np.mean([r['wsr'] for r in rows])),
                            seeds=[r['wsr'] for r in rows]))
    best = max((r for r in results if r['k']>1),key=lambda r:(r['mean'],-r['k']))
    write_json(OUT/'forecast-long-selection.json',dict(protocol=PROTOCOL_ID,screen=results,long_arm=best,
        rule='Select multi-snapshot hypothesis by three-seed full-development mean WSR; compare with K=1 using the same objective, steps, optimizer and samples.'))
    print('Selected', best, flush=True)
    train, dev = load_routes('train'), load_routes('dev')
    for seed in range(3):
        for k in (best['k'],1):
            run(k,seed,train,dev,4096,best['auxiliary'])


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
