"""Combine three independently initialized nonlinear posterior forecasts on development maps."""
import json
import shutil
from pathlib import Path

import numpy as np
from .predict_nonlinear import OUT,LINEAR,seed_folder
from .predict_study import ROOT,PROTOCOL_ID,aggregate,digest,paired_maps,write_json


def read(p):return json.loads(p.read_bytes())


def run():
    root=OUT.parent
    stats=[];fits=[];saved=[];rates=[];scores={}
    for seed in (0,1,2):
        f=seed_folder(seed);stats.append(read(f/'evaluation.json'))
        train_meta=root/'k8-nonlinear-seed0-refit'/'fit.json' if seed==0 else f/'fit.json'
        cfg=read(train_meta);fits.append(cfg)
        if cfg['seed']!=seed or cfg['beta']!=1. or cfg['epoch']!=12 or digest(f/'net.pt')!=cfg['net_sha256']:
            raise ValueError('Expected three independent final epoch-12 checkpoints')
        saved.append(cfg['net_sha256']);rates.append(stats[-1]['frozen_candidate_pool'])
    if len(set(saved))!=3 or read(root/'k8-nonlinear-seed0-refit/refit.json')['max_parameter_delta']!=0:
        raise ValueError('Seed identity or exact seed-0 refit mismatch')
    freeze=root/'source';freeze.mkdir(exist_ok=True)
    for key,sha in fits[0]['source_sha256'].items():
        path=Path(__file__).parent/key
        if digest(path)!=sha or any(v['source_sha256'][key]!=sha for v in fits):raise ValueError('Training source changed across seeds')
        target=freeze/key
        if target.exists() and digest(target)!=sha:raise ValueError('Existing source snapshot differs')
        if not target.exists():shutil.copyfile(path,target)
    baseline=read(LINEAR/'summary.json')['map_wsr']
    scores['fixed_gaussian_wmmse']=paired_maps([r['fixed_solver']['nonlinear']['map_wsr'] for r in stats],baseline)
    def mapmean(rows):return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    scores['identical_28_candidate_ranking']=paired_maps([r['nonlinear']['map_wsr'] for r in rates],mapmean([r['linear']['map_wsr'] for r in rates]))
    risk_rows=[]
    for seed in (0,1,2):
        file=seed_folder(seed)/'empirical-evaluation.json'
        if file.exists():risk_rows.append(read(file))
    if len(risk_rows)==3:
        ref=risk_rows[0]['linear_reference']['map_wsr']
        for arm in ('nonlinear_mean_old_table','nonlinear_mean_new_table'):
            maps=[]
            for r in risk_rows:
                maps.append({m:ref[m]+delta for m,delta in r[arm]['paired_map_difference'].items()})
            scores[arm]=paired_maps(maps,ref)
    fitting=[dict(seed=c['seed'],cpu_wall_seconds=c['total_seconds'],feature_build_seconds=c['data_seconds'],
                    link_draws=c['covered_link_draws'],eligible_links=c['eligible_train_links'],sha256=c['net_sha256']) for c in fits]
    result=dict(protocol=PROTOCOL_ID,split='development',frames=624,training_device='CPU',backbone='none',
                k=8,parameters=fits[0]['parameters'],independent_seeds=[0,1,2],fixed_epochs=12,fixed_beta=1.,
                training=fitting,source_sha256=fits[0]['source_sha256'],paired=scores,
                diagnostics=[r['projected_errors'][1] for r in stats],common_pool_linear_seed_means=[r['linear']['mean_wsr_bit_s_hz'] for r in rates],
                scale_equivariance_max=max(r['largest_scale_equivariance_error'] for r in stats),
                empirical_seeds_completed=len(risk_rows),note='Only the small, train-supervised directional posterior is learned. '+
                'Each paired ranking arm sees exactly the same 28 beams within its seed. Intervals resample eight whole development maps.')
    write_json(root/'three-seed.json',result)
    md=['# 八帧非线性方向后验','','CPU网络独立学习四端口方向校正，共29,800参数。三个种子使用相同的12轮训练及单位校正强度。',
        '每项评测使用8张开发图、16条路线、624个发送帧，并先在地图内平均种子。','',
        '| 同口径比较 | 非线性种子0 / 1 / 2 | 均值 | 线性对照 | 配对差 [95%区间] |','|---|---:|---:|---:|---:|']
    names={'fixed_gaussian_wmmse':'固定高斯后验WMMSE','identical_28_candidate_ranking':'同一28候选集合选束',
           'nonlinear_mean_old_table':'经验保护WMMSE，保留原误差表','nonlinear_mean_new_table':'经验保护WMMSE，重估误差表'}
    for key,v in scores.items():
        seeds=' / '.join(f'{s:.3f}' for s in v['seed_means']);lo,hi=v['ci95']
        md.append(f"| {names[key]} | {seeds} | {v['model']:.3f} | {v['baseline']:.3f} | {v['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    md+=['','## 重算','','```powershell',
         'python -m d2d_opt.predict_nonlinear --epochs 12 --seed 0',
         'python -m d2d_opt.predict_nonlinear --epochs 12 --seed 0 --fixed --verify-seed0',
         'foreach ($s in 1,2) { python -m d2d_opt.predict_nonlinear --epochs 12 --seed $s --fixed }',
         'foreach ($s in 0,1,2) {','    python -m d2d_opt.predict_nonlinear_eval --seed $s',
         '    python -m d2d_opt.predict_nonlinear_risk --seed $s','}',
         'python -m d2d_opt.predict_nonlinear_report','```','']
    (root/'three-seed.md').write_text('\n'.join(md),encoding='utf8')
    print({k:(v['model'],v['difference'],v['ci95']) for k,v in scores.items()},flush=True)


if __name__=='__main__':run()
