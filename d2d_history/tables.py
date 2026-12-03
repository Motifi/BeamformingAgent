"""Build the paired development tables and history-length figure after physical rescoring."""
from collections import defaultdict
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .rescore import RESULTS, write_csv
from .statistics import paired_maps


def read(path):
    return json.loads(path.read_bytes())


def average_maps(rows):
    keys = sorted(rows[0])
    if any(set(row) != set(keys) for row in rows):
        raise ValueError('Maps are not paired')
    return {k:float(np.mean([row[k] for row in rows])) for k in keys}


def timing_table(selected, baseline_keys):
    rows, pooled = [], []

    def add(name, device, ms):
        ms = np.asarray(ms)
        if not np.all(np.isfinite(ms)) or np.min(ms)<0:
            raise ValueError('Invalid latency samples')
        p50,p95,p99 = np.percentile(ms,[50,95,99])
        rows.append(dict(method=name,device=device,calls=len(ms),p50_ms=p50,p95_ms=p95,p99_ms=p99,
                         on_time_calls=int((ms<=12).sum()),on_time_rate=float((ms<=12).mean())))

    for k in sorted(baseline_keys):
        folder = RESULTS/'baseline'/f'k{k}'
        if (folder/'latency.npz').exists():
            with np.load(folder/'latency.npz',allow_pickle=False) as data:
                add(f'WMMSE K={k}', 'CPU', data['ms'])
    for seed in range(3):
        path = RESULTS/'model'/selected/f'seed-{seed}'/'latency-replay.json'
        if path.is_file():
            row = read(path)
            add(f'{selected} seed {seed}',row['hardware'],row['samples_ms'])
            pooled.extend(row['samples_ms'])
    if len(pooled)==3*624:
        add(f'{selected} pooled',row['hardware'],pooled)
    if rows:
        write_csv(RESULTS/'latency.csv',rows)


def generate():
    scores = read(RESULTS/'dev-rescored.json')['runs']
    groups = defaultdict(dict)
    base = {}
    for run, result in scores.items():
        if run.startswith('model/'):
            _, group, seed = run.split('/')
            groups[group][int(seed.split('-')[1])] = result
        else:
            base[int(run.split('/k')[1])] = result
    seedset = {0,1,2}
    if not {1,4,8,16}.issubset(base):
        raise ValueError('Incomplete baseline sweep')
    metrics = {}
    rows = []
    for group, by_seed in sorted(groups.items()):
        if set(by_seed) != seedset:
            continue
        def maps(field):
            return [by_seed[s][field]['map_wsr'] for s in sorted(seedset)]
        k = int(group.split('-')[0][1:])
        model = maps('updated')
        first = average_maps(maps('first'))
        matched = paired_maps(model,base[k]['updated']['map_wsr'])
        update = paired_maps(model,first)
        config = read(RESULTS/'model'/group/'seed-0/config.json')
        costs = [read(RESULTS/'model'/group/f'seed-{s}/metrics.json') for s in sorted(seedset)]
        row = dict(config=group,k=k,steps=config['steps'],batch=config['batch'],
                   model=matched['model'],first=update['baseline'],update_gain=update['difference'],
                   wmmse=matched['baseline'],model_gain=matched['difference'],model_gain_pct=matched['gain_pct'],
                   ci_low=matched['ci95'][0],ci_high=matched['ci95'][1],
                   train_seconds_3seeds=sum(c['seconds_training'] for c in costs),
                   distinct_train_frames_per_seed=','.join(str(c['unique_frames']) for c in costs))
        rows.append(row)
        metrics[group] = dict(versus_wmmse=matched, versus_first=update, updated_maps=average_maps(model),
                              first_maps=first, k=k, steps=config['steps'], seeds=[0,1,2])
    if not rows:
        raise ValueError('No complete three-seed configuration')
    rows.sort(key=lambda r:(-r['model'], r['k'], 'lora' in r['config']))
    selected = rows[0]['config']
    timing_table(selected,base)
    best_k = max(sorted(base), key=lambda k:base[k]['updated']['mean_wsr_bit_s_hz'])
    win = metrics[selected]
    dev_pass = (win['versus_wmmse']['ci95'][0]>0
                and min(win['versus_wmmse']['seed_means'])>win['versus_wmmse']['baseline'])
    history = []
    for k in sorted(base):
        plain = f'k{k:02d}-frozen-aux0-s512-b16'
        if plain not in metrics:
            raise ValueError(f'Missing initial three-seed K={k} comparison')
        data = metrics[plain]['versus_wmmse']
        ar = metrics.get(f'k{k:02d}-ar-frozen-aux0-s512-b16')
        aux = metrics.get(f'k{k:02d}-ar-frozen-aux8-s512-b16')
        history.append(dict(k=k, wmmse=data['baseline'],model=data['model'],
                            forecast_encoding=ar['versus_wmmse']['model'] if ar else None,
                            forecast_gram_aux=aux['versus_wmmse']['model'] if aux else None,
                            **{f'seed_{i}':s for i,s in enumerate(data['seed_means'])}))
    write_csv(RESULTS/'main-dev.csv', rows)
    write_csv(RESULTS/'history-length.csv', history)
    curves = []
    for group, seeds in groups.items():
        for seed in sorted(seeds):
            for sample in read(RESULTS/'model'/group/f'seed-{seed}/curve.json'):
                curves.append(dict(config=group,seed=seed,step=sample['step'],draws=sample['draws'],
                                   different_frames=sample['unique_frames'],routes=sample['unique_routes'],
                                   maps=sample['unique_maps'],training_seconds=sample['seconds_training'],
                                   wall_seconds=sample['wall_seconds'],dev_wsr=sample['wsr'],
                                   first_wsr=sample['first_wsr'],cross_gram_mse=sample['cross_unit_gram_mse']))
    write_csv(RESULTS/'learning-curves.csv',curves)
    # Every paired architecture or history comparison uses the same seed set.
    schedules = {}
    for group, by_seed in sorted(groups.items()):
        for seed in sorted(by_seed):
            meta = read(RESULTS/'model'/group/f'seed-{seed}/config.json')
            key = (meta['steps'],meta['batch'],seed)
            if schedules.setdefault(key,meta['schedule_sha256'])!=meta['schedule_sha256']:
                raise ValueError(f'Unmatched training samples for {group} seed {seed}')
    comparisons = []
    for group in sorted(metrics):
        k = metrics[group]['k']
        previous_k = max((smaller for smaller in base if smaller<k), default=k)
        candidates = {group.replace(f'k{k:02d}-','k01-',1), group.replace('lora','frozen'),
                      group.replace(f'k{k:02d}-', f'k{previous_k:02d}-',1),
                      group.replace('-ar-', '-'), group.replace('-logscale-', '-'),
                      group.replace('-aux8-', '-aux0-'), f'k{k:02d}-frozen-aux0-s512-b16',
                      group.replace('-s4096-', '-s512-')}
        for ref in sorted((candidates & metrics.keys()) - {group}):
            result = paired_maps([groups[group][s]['updated']['map_wsr'] for s in range(3)],metrics[ref]['updated_maps'])
            comparisons.append(dict(method=group,control=ref,method_wsr=result['model'],control_wsr=result['baseline'],
                                    difference=result['difference'],ci_low=result['ci95'][0],ci_high=result['ci95'][1]))
    write_csv(RESULTS/'paired-ablations.csv',comparisons)
    payload = dict(selected=selected, best_wmmse_k=best_k, development_gate_passed=dev_pass,
                   matched_sample_hashes={f'{n}x{b}/seed-{s}':h for (n,b,s),h in sorted(schedules.items())},
                   baseline_k16_minus_k8=paired_maps([base[16]['updated']['map_wsr']],base[8]['updated']['map_wsr']),
                   configurations=metrics)
    (RESULTS/'paired-results.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    x = [r['k'] for r in history]
    fig, ax = plt.subplots(figsize=(7.2,4.2), layout='constrained')
    for s in range(3):
        ax.plot(x,[r[f'seed_{s}'] for r in history],c='#9bb9d1',lw=1,alpha=.85,
                label='Raw encoding, individual seeds' if s==0 else None)
    ax.plot(x,[r['model'] for r in history],'o-',c='#18527c',label='LFM three-seed mean (512 steps)')
    with_forecast = [r for r in history if r['forecast_encoding'] is not None]
    if with_forecast:
        ax.plot([r['k'] for r in with_forecast], [r['forecast_encoding'] for r in with_forecast],
                'D--',c='#27704f',label='LFM with forecast slot (512 steps)')
    with_aux = [r for r in history if r['forecast_gram_aux'] is not None]
    if with_aux:
        ax.plot([r['k'] for r in with_aux], [r['forecast_gram_aux'] for r in with_aux],
                '^-.',c='#80528c',label='LFM with forecast slot and Gram loss (512 steps)')
    ax.plot(x,[r['wmmse'] for r in history],'s-',c='#ac481f',label='Causal prediction + WMMSE')
    ax.set_xticks(x)
    ax.set_xlabel('History length (synchronous snapshots)')
    ax.set_ylabel('Development WSR (bit/s/Hz)')
    ax.grid(axis='y',alpha=.22)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=9)
    fig.savefig(RESULTS/'history-length.png',dpi=180)
    plt.close(fig)
    control = selected.replace(selected.split('-')[0],'k01',1)
    fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
    for group in dict.fromkeys((selected,control)):
        if group not in metrics:
            continue
        color = '#20527e' if group==selected else '#9b5c31'
        by_seed = [sorted([r for r in curves if r['config']==group and r['seed']==s], key=lambda r:r['step']) for s in range(3)]
        steps = [r['step'] for r in by_seed[0]]
        matrix = np.asarray([[r['dev_wsr'] for r in rows] for rows in by_seed])
        ax.plot(steps,matrix.mean(0),marker='o',color=color,label=f"K={metrics[group]['k']}, three-seed mean")
        ax.fill_between(steps,matrix.min(0),matrix.max(0),color=color,alpha=.14)
    ax.axhline(win['versus_wmmse']['baseline'],ls='--',lw=1.3,c='#545454',
               label=f"Causal WMMSE, K={win['k']}")
    ax.set(xlabel='AdamW steps',ylabel='Development WSR (bit/s/Hz)')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22)
    ax.legend(frameon=False,fontsize=9)
    fig.savefig(RESULTS/'selected-learning-curve.png',dpi=180)
    plt.close(fig)
    print(selected, 'best baseline K',best_k, 'development gate',dev_pass)


if __name__ == '__main__':
    generate()
