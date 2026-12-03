"""Recompute development history, posterior and per-route first-beam comparisons."""
import json
from .predict_study import OUT, ROOT, PROTOCOL_ID, aggregate, load_routes, paired_maps, write_json
from d2d_beamforming.metrics import score_physical
import numpy as np


def report():
    dev = load_routes('dev')
    rows = []
    old = ROOT/'results/history-v1/baseline'
    folders = [old/f'k{k}' for k in (1,4,8,16,24)] + sorted(p.parent for p in OUT.glob('*/summary.json'))
    for folder in folders:
        record = json.loads((folder/'summary.json').read_bytes())
        with np.load(folder/'dev-beams.npz') as archive:
            maps, routes, frames = (archive[key] for key in ('map_id','route','frame'))
            step_scores, first_scores = [], []
            for route in dev:
                keep = (maps==route.map_id) & (routes==route.route_id)
                np.testing.assert_array_equal(frames[keep],route.frames)
                weights = np.broadcast_to(route.weights,(len(route.frames),8))
                beams = archive['beam'][keep]
                truth = route.h[route.frames]
                step_scores.extend(score_physical(truth,beams,weights,route.noise_w)[1])
                first_scores.extend(score_physical(truth,np.broadcast_to(beams[:1],beams.shape),weights,route.noise_w)[1])
            step = aggregate(maps,routes,np.array(step_scores))
            first = aggregate(maps,routes,np.array(first_scores))
            np.testing.assert_allclose(step['mean_wsr_bit_s_hz'],record['mean_wsr_bit_s_hz'],atol=1e-7,rtol=0.)
        rows.append(dict(k=record['k'], path=folder.relative_to(ROOT).as_posix(),
                         name=folder.name if folder.parent==OUT else 'registered',
                         step_wsr=step['mean_wsr_bit_s_hz'], per_map=step['map_wsr'],
                         first_wsr=first['mean_wsr_bit_s_hz'], first_per_map=first['map_wsr'],
                         paired_update_vs_first=paired_maps([step['map_wsr']],first['map_wsr']),
                         seconds=record.get('seconds',record.get('wall_seconds'))))
    ks = (1,4,8,16,24)
    best = {k:max((r for r in rows if r['k']==k),key=lambda r:r['step_wsr']) for k in ks}
    comparisons = {k:paired_maps([r['per_map']],best[1]['per_map']) for k,r in best.items()}
    adjacent = {k:paired_maps([best[k]['per_map']],best[prev]['per_map']) for prev,k in zip(ks,ks[1:])}
    multi = {r['k']:r for r in rows if r['name']==f"k{r['k']}-multiscale-2.0-1e-05-backtest-risk"}
    same_method = {f'{a}->{b}':paired_maps([multi[b]['per_map']],multi[a]['per_map'])
                   for a,b in [(8,16),(16,24)] if a in multi and b in multi}
    write_json(OUT/'history.json',dict(protocol_id=PROTOCOL_ID, split='development', maps=8,routes=16,send_frames=624,
              records=rows, best_by_k={k:v['name'] for k,v in best.items()},paired_vs_k1=comparisons,
              paired_vs_previous_k=adjacent, same_multiscale_method=same_method,
              selection='Exploratory full development WSR within each K'))
    text = ['# Causal predictor and WMMSE on synchronous development CSI','',
            'All methods use the same 624 send frames, 16 routes and eight maps. Scores use equal map weights. '
            'The highest development WSR selects the method within each history length.','',
            '| K | Selected predictor | Updated WSR | Reuse first beam | Update gain | Gain over K1 [95% interval] |',
            '|---:|---|---:|---:|---:|---:|']
    for k,row in best.items():
        diff = comparisons[k]
        lo,hi = diff['ci95']
        text.append(f"| {k} | `{row['name']}` | {row['step_wsr']:.4f} | {row['first_wsr']:.4f} | "
                    f"{row['paired_update_vs_first']['difference']:.4f} | {diff['difference']:.4f} [{lo:.4f}, {hi:.4f}] |")
    text += ['', '## All completed candidates', '', '| K | Method | Updated WSR | Reuse first beam |', '|---:|---|---:|---:|']
    for r in sorted(rows,key=lambda row:(row['k'],row['step_wsr'])):
        text.append(f"| {r['k']} | `{r['name']}` | {r['step_wsr']:.4f} | {r['first_wsr']:.4f} |")
    text += ['', '## Matched multi-scale history selection and uncertainty estimation', '',
             '| Histories | Paired true WSR difference | Development 95% interval |','|:---|---:|---:|']
    for label,v in same_method.items():
        text.append(f"| {label} | {v['difference']:.4f} | [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] |")
    text += ['', '## Reproduction', '', '```powershell',
             'foreach ($k in 4,8,16,24) { python -m d2d_opt.predict_study screen --k $k }',
             'foreach ($k in 8,16,24) { python -m d2d_opt.predict_study multiscale --k $k }',
             'python -m d2d_opt.predict_study recency --k 8']
    configurations=[(4,'["fb",3,1e-7]'),(8,'["fb",4,1e-5]'),(16,'["fb",8,0.0001]'),
                    (24,'["fb",12,0.0001]'),(8,'["multiscale",2.0,1e-5]'),
                    (16,'["multiscale",2.0,1e-5]'),(24,'["multiscale",2.0,1e-5]')]
    for k,params in configurations:
        text.append(f"python -m d2d_opt.predict_study confirm --k {k} --params '{params}'")
        text.append(f"python -m d2d_opt.predict_risk --k {k} --params '{params}'")
    text += [
             'python -m d2d_opt.predict_transfer',
             'python -m d2d_opt.predict_transfer --refine',
             'python -m d2d_opt.predict_ablate',
             "foreach ($name in 'k8-fb-4-1e-05-backtest-risk','k8-residual-transfer','k24-multiscale-2.0-1e-05-backtest-risk') {",
             '    python -m d2d_opt.predict_check $name --interface',
             '    python -m d2d_opt.predict_check $name',
             '    python -m d2d_opt.predict_check $name --latency', '}',
             'python -m d2d_opt.predict_report','python -m d2d_opt.predict_regime', '```', '']
    (OUT/'history.md').write_text('\n'.join(text), encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(7.0,4.25),layout='constrained')
    legacy = [r for r in rows if r['name']=='registered']
    ax.plot(ks,[r['step_wsr'] for r in legacy],marker='o',label='Registered causal WMMSE')
    ax.plot(ks,[best[k]['step_wsr'] for k in ks],marker='s',label='Development-selected causal WMMSE')
    ax.plot(ks,[best[k]['first_wsr'] for k in ks],marker='^',ls='--',label='Reuse each route’s first beam')
    ax.set(xlabel='Causal history (frames)',ylabel='True WSR (bit/s/Hz)',xticks=ks)
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(OUT/'history.png',dpi=170)
    plt.close(fig)
    print([(k,best[k]['name'],best[k]['step_wsr']) for k in ks],flush=True)


if __name__=='__main__':
    report()
