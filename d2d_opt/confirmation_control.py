"""A reusable complete raw-development replay for a same-history empirical WMMSE."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
import shutil

from .confirmation import (BASE,DRY,ROOT,PROTOCOL_ID,ROLES,Control,route_beams,summarize,
                           file_digest,load_routes,save_npz,write_json,read,fingerprint,manifest)
from .confirmation_engine import protected
import numpy as np
import scipy


def selected(k):
    review=read(ROOT/BASE/'dev-review.json');name=review['best_control'][str(k)]
    ref=review['controls'][str(k)][name];file=ROOT/ref['beam_file'];run=read(file.parent/'summary.json')
    if run.get('draws')!=64 or run.get('frames')!=624 or run.get('k')!=k:
        raise ValueError('Expected a full registered empirical comparison')
    if k==8:
        family='k8-residual-transfer' if 'transfer' in file.parent.parent.name else 'k8-fb-4-1e-05-backtest-risk'
    else:family=f'k{k}-multiscale-2.0-1e-05-backtest-risk'
    ctrl=dict(k=k,solver='empirical',steps=int(file.stem.split('-')[-1]),amplitude=run['amplitude'],
              posterior_folder=(BASE/'prediction'/family).as_posix(),
              residual_table=(file.parent.parent/'train-residuals.npz').relative_to(ROOT).as_posix())
    return name,ctrl,dict(path=ref['beam_file'],sha256=ref['file_sha256'],mean_wsr=ref['wsr'])


def contract(ctrl,ref):
    folder=ROOT/ctrl['posterior_folder'];files=[folder/'calibration.npz',folder/'summary.json',ROOT/ctrl['residual_table'],ROOT/ref['path']]
    for path in ('d2d_opt/predict_doppler.py','d2d_opt/predict_risk.py','d2d_opt/predict_transfer.py','d2d_opt/portfolio.py',
        'd2d_history/baseline_solver.py','d2d_history/baseline_predictor.py','d2d_history/baseline.py',
        'd2d_history/data.py','d2d_beamforming/metrics.py','d2d_beamforming/simulation.py',
        'protocol/splits.json','protocol/history-csi-v1.json','protocol/simulation.json'):
        files.append(ROOT/path)
    return dict(control=ctrl,dev_reference=ref,files={p.relative_to(ROOT).as_posix():file_digest(p) for p in files},
                numeric_code=fingerprint([inspect.getsource(x) for x in (Control,protected,route_beams,summarize)]),
                numpy=np.__version__,scipy=scipy.__version__)


def share_folder(k,name):return DRY/'controls'/f'k{k}'/name


def worker(route,spec):
    return route_beams(route,spec,'control',Control(spec['control']))


def replay(k):
    name,ctrl,ref=selected(k);root=share_folder(k,name);root.mkdir(parents=True,exist_ok=True)
    frozen=contract(ctrl,ref);original=ROOT/ref['path']
    if file_digest(original)!=ref['sha256']:raise ValueError('Changed registered development reference')
    if (root/'control.json').exists():
        rec=read(root/'control.json')
        if rec['contract_sha256']==fingerprint(frozen) and file_digest(root/'control.npz')==rec['beam_file_sha256']:
            print('Verified existing independent raw-development replay',rec['updated']['mean_wsr_bit_s_hz']);return
    from itertools import repeat
    dev=load_routes('dev');spec={'control':ctrl,'method':{'k':k}}
    with ProcessPoolExecutor(3) as pool:
        beams=np.concatenate(list(pool.map(worker,dev,repeat(spec))))
    data,scores=summarize(dev,beams)
    with np.load(original,allow_pickle=False) as a:
        for key in ('map_id','route','frame'):np.testing.assert_array_equal(data[key],a[key])
        delta=abs(data['wsr']-a['wsr']);old=a['beam']
        proj=lambda b:b[..., :,None]*b[...,None,:].conj()/1e-4
        check=dict(max_frame_wsr_difference=float(delta.max()),mean_frame_wsr_difference=float(delta.mean()),
                   max_beam_projector_difference=float(np.max(abs(proj(beams)-proj(old)))),
                   mean_wsr_difference_from_registration=float(scores['updated']['mean_wsr_bit_s_hz']-ref['mean_wsr']))
    if check['max_frame_wsr_difference']>.02 or abs(check['mean_wsr_difference_from_registration'])>.0005:
        raise ValueError(f'Raw control diverged from archive: {check}')
    if frozen!=contract(ctrl,ref):raise ValueError('Control inputs changed during replay')
    out=root/'control.npz';save_npz(out,protocol_id=PROTOCOL_ID,**data)
    write_json(root/'control.json',dict(role='control',k=k,control_name=name,contract=frozen,contract_sha256=fingerprint(frozen),
                frames=len(beams),beam_file_sha256=file_digest(out),**scores,archive_check=check))
    print(name,scores['updated']['mean_wsr_bit_s_hz'],check,flush=True)


def bind(spec):
    control=spec['control'];name=spec['control_name'];root=share_folder(control['k'],name)
    rec=read(root/'control.json');ref=spec['dev_reference']['control']
    if rec['contract_sha256']!=fingerprint(contract(control,ref)) or file_digest(root/'control.npz')!=rec['beam_file_sha256']:
        raise ValueError('Stored control replay belongs to different numeric inputs or solver')
    dest=DRY/spec['candidate']/name;dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'control.npz',dest/'control.npz')
    origin=dict(source=(root/'control.json').relative_to(ROOT).as_posix(),source_sha256=file_digest(root/'control.json'),
                verification='Raw-CSI 624-frame replay of the identical solver, fitted posterior, dataset index and numeric source.')
    write_json(dest/'control.json',dict(rec,spec_sha256=fingerprint(spec),inputs_sha256=fingerprint(manifest(spec)),origin=origin))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--k',type=int,choices=(8,16,24),required=True)
    replay(p.parse_args().k)
