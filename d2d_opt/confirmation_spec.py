"""Bind an archived development choice to raw-CSI inference and its frozen inputs."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

from d2d_beamforming.simulation import ROOT,file_digest
from d2d_inkling.schema import SMALL_BACKBONES


BASE=Path('results/optimization-v2')
DEFAULT='hidden-rate-transfer-n32-s12-multiple-ranked'
SEEDS=(0,1,2)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def specification(name,prior_control=None):
    review=read(ROOT/BASE/'dev-review.json')
    group=review['groups'][name]
    k=group['k']
    rows=group['seeds']
    if set(rows)!={str(s) for s in SEEDS}:
        raise ValueError('All three candidate seed archives are required')
    if review['frames']!=624 or review['protocol']!='mobile-d2d-sync-variable-history-v1':
        raise ValueError('Unrecognized development panel')
    archives={str(s):rows[str(s)]['beam_file'] for s in SEEDS}
    first=Path(archives['0'])
    if first.name=='ranked.npz':
        source=read(ROOT/first.parent/'summary.json')
        if 'model_folder' in source:
            model=BASE/'learned'/source['model_folder']
        else:
            target=read(ROOT/first.parent.parent/'decode-audit.json')['checkpoint_sha256']
            matches=[p.parent.parent.relative_to(ROOT) for p in (ROOT/BASE/'learned').glob('*/seed-0/metrics.json')
                     if read(p).get('checkpoint_sha256')==target]
            if len(matches)!=1:raise ValueError('Cannot uniquely identify archived seed-0 model from decode audit')
            model=matches[0]
        rank_folder=Path(source.get('rank_folder',BASE/'rate-rank/s512-stride4'))
        if rank_folder.is_absolute():rank_folder=rank_folder.relative_to(ROOT)
        method=dict(k=k,head='ranked',steps=source['steps'],draws=source['draws'],multiple=source['multiple'],
                    model_folder=model.as_posix(),rank_folder=rank_folder.as_posix())
    elif first.name=='frames.npz':
        model=first.parent.parent
        method=dict(k=k,head='native',steps=group['arguments']['eval_refine'],model_folder=model.as_posix())
    else:
        raise ValueError('Expected the native head or an archived ranked-candidate head')
    ctrl_name=prior_control or review['best_control'][str(k)]
    ctrl=review['controls'][str(k)][ctrl_name]
    if ctrl_name=='k8-residual-transfer-protected-64' and k==8:
        control=dict(k=k,solver='protected',steps=64,posterior_folder=(BASE/'prediction/k8-residual-transfer').as_posix())
    elif ctrl_name.startswith('empirical-') and k in (8,16,24):
        path=Path(ctrl['beam_file'])
        saved=read(ROOT/path.parent/'summary.json')
        if saved['draws']!=64 or saved['k']!=k:
            raise ValueError('Unexpected empirical control budget')
        if k==8:
            folder='k8-residual-transfer' if 'transfer' in path.parent.parent.name else 'k8-fb-4-1e-05-backtest-risk'
        else:
            folder=f'k{k}-multiscale-2.0-1e-05-backtest-risk'
        control=dict(k=k,solver='empirical',steps=int(path.stem.split('-')[-1]),amplitude=saved['amplitude'],
                     residual_table=(path.parent.parent/'train-residuals.npz').as_posix(),
                     posterior_folder=(BASE/'prediction'/folder).as_posix())
    else:
        raise ValueError(f'No verified raw-history runner for strongest K{k} control {ctrl_name}')
    expectations={str(s):{'path':archives[str(s)],'sha256':rows[str(s)]['file_sha256'],'mean_wsr':rows[str(s)]['wsr']} for s in SEEDS}
    expectations['control']=dict(path=ctrl['beam_file'],sha256=ctrl['file_sha256'],mean_wsr=ctrl['wsr'])
    return dict(version=1,protocol=review['protocol'],candidate=name,method=method,control=control,control_name=ctrl_name,
                dev_reference=expectations,seeds=list(SEEDS),backbone='lfm2-230m',revision=SMALL_BACKBONES['lfm2-230m']['revision'])


def manifest(spec):
    import torch
    method=spec['method']; control=spec['control']; k=method['k']
    paths=[Path(p) for p in ('protocol/history-study-v1.json','protocol/history-csi-v1.json','protocol/simulation.json','protocol/splits.json',
        'd2d_beamforming/simulation.py','d2d_beamforming/metrics.py','d2d_beamforming/evaluation.py',
        'd2d_history/statistics.py','d2d_history/data.py','d2d_history/baseline_solver.py','d2d_history/baseline.py',
        'd2d_history/baseline_predictor.py','d2d_history/baseline_refine.py','d2d_opt/predict_risk.py',
        'd2d_opt/predict_transfer.py','d2d_opt/predict_doppler.py','d2d_opt/predict_study.py','d2d_opt/portfolio.py','d2d_opt/rate_rank.py',
        'd2d_inkling/schema.py','d2d_inkling/small_backbone.py','d2d_inkling/backbone.py','d2d_opt/confirmation_engine.py',
        'd2d_opt/confirmation_spec.py','d2d_opt/confirmation.py','d2d_opt/confirmation_control.py')]
    backbone=Path('.research/pretrained')/spec['backbone']
    paths.extend((backbone/'config.json',backbone/'model.safetensors'))
    registered=SMALL_BACKBONES[spec['backbone']]
    config_bytes=(ROOT/backbone/'config.json').read_bytes()
    blob=hashlib.sha1(f'blob {len(config_bytes)}\0'.encode()+config_bytes).hexdigest()
    if spec['revision']!=registered['revision'] or blob!=registered['config_blob']:
        raise ValueError('Backbone revision or config differs from registration')
    if file_digest(ROOT/backbone/'model.safetensors')!=registered['weights_sha256']:
        raise ValueError('Pretrained backbone weights disagree with registered revision')
    cal=Path(control['posterior_folder']); paths.extend([cal/'summary.json',cal/'calibration.npz'])
    if control['solver']=='empirical':
        t=Path(control['residual_table']); paths.append(t)
        source=read((ROOT/spec['dev_reference']['control']['path']).parent/'summary.json')
        if source['calibration_hash']!=file_digest(ROOT/t): raise ValueError('Changed train residual table')
    for role,rec in spec['dev_reference'].items():
        ref=Path(rec['path'])
        if file_digest(ROOT/ref)!=rec['sha256']:raise ValueError(f'Changed reference for {role}')
        paths.append(ref)
    for seed in SEEDS:
        directory=Path(method['model_folder'])/f'seed-{seed}'
        cfg=read(ROOT/directory/'config.json'); metrics=read(ROOT/directory/'metrics.json')
        if cfg['seed']!=seed or cfg['history']!=k or cfg['protocol']!=spec['protocol']:
            raise ValueError('Wrong seed, K or protocol in checkpoint registration')
        if file_digest(ROOT/directory/'checkpoint.pt')!=metrics['checkpoint_sha256']:
            raise ValueError(f'Checkpoint no longer matches archived seed {seed}')
        ck=torch.load(ROOT/directory/'checkpoint.pt',weights_only=True,map_location='cpu',mmap=True)
        if ck.get('revision')!=spec['revision'] or not ck.get('tokenizer') or not ck.get('head'):
            raise ValueError(f'Incomplete or incompatible task checkpoint for seed {seed}')
        if cfg['arguments'].get('adapter')=='lora' and not ck.get('adapters'):
            raise ValueError(f'Missing LoRA checkpoint tensors for seed {seed}')
        paths.extend([directory/'checkpoint.pt',directory/'config.json',directory/'metrics.json'])
        for name,h in cfg['source_sha256'].items():
            path=directory/name
            if file_digest(ROOT/path)!=h: raise ValueError(f'Changed model source {path}')
            paths.append(path)
        if (ROOT/directory/'learned_spec.py').exists():
            paths.append(directory/'learned_spec.py')
        if method['head']=='ranked':
            rank=Path(method['rank_folder'])/f'seed-{seed}'/'ranker.pt'
            recorded=Path(spec['dev_reference'][str(seed)]['path']).parent/'summary.json'
            audit=recorded.parent.parent/'decode-audit.json'
            if read(ROOT/audit)['checkpoint_sha256']!=metrics['checkpoint_sha256']:raise ValueError('Wrong ranked model checkpoint')
            ranked=read(ROOT/recorded)
            declared=Path(ranked.get('rank_folder',BASE/'rate-rank/s512-stride4'))
            if declared.is_absolute():declared=declared.relative_to(ROOT)
            if (declared.as_posix()!=method['rank_folder'] or ranked['seed']!=seed or
                ranked['ranker_sha256']!=file_digest(ROOT/rank)):
                raise ValueError(f'Changed ranker registration or checkpoint for seed {seed}')
            paths.extend([rank,recorded,audit])
    # Model constructors initialize calibration buffers before restoring the checkpoint.
    # The multi-proposal ranked head also evaluates the train-fitted transfer dictionaries.
    for label in ('k8-fb-4-1e-05','k8-fb-4-1e-05-backtest-risk','k8-residual-transfer'):
        paths.append(BASE/'prediction'/label/'calibration.npz')
    if k in (16,24):
        paths.append(BASE/f'prediction/k{k}-multiscale-2.0-1e-05-backtest-risk/calibration.npz')
        order={16:8,24:12}[k]
        risk=read(ROOT/Path(method['model_folder'])/'seed-0/config.json')['arguments'].get('risk',False)
        suffix='-backtest-risk' if risk else ''
        paths.append(BASE/f'prediction/k{k}-fb-{order}-0.0001{suffix}/calibration.npz')
    files={p.as_posix():file_digest(ROOT/p) for p in sorted(set(paths))}
    runtime=dict(python=platform.python_version(),cuda=torch.version.cuda)
    return dict(files=files,revision=spec['revision'],runtime=runtime,packages={name:importlib.metadata.version(name) for name in
                ('numpy','scipy','safetensors','torch','transformers')})
