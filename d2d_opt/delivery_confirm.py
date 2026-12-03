"""Time the actual registered Method or Control from a fresh CPU CSI window to a CPU beam."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import PROTOCOL_ID,history,load_routes
from . import confirmation_engine
from .delivery import OUT


def spec_for(a):
    if a.spec:
        locked=json.loads(a.spec.read_bytes())
        return locked[a.role]
    if a.role!='method' or not a.model_folder or not a.k:
        raise ValueError('Specify a confirmation spec, or a model folder and history length')
    spec=dict(model_folder=a.model_folder,k=a.k,head=a.head,steps=a.steps)
    if a.head=='ranked':
        if not a.rank_folder:
            raise ValueError('Ranked method needs the frozen ranker folder')
        spec.update(rank_folder=a.rank_folder,draws=a.draws,multiple=a.multiple)
    return spec


def run(a,spec,seed):
    started=perf_counter()
    engine=confirmation_engine.Method(spec,seed) if a.role=='method' else confirmation_engine.Control(spec)
    dev=load_routes('dev')
    k=spec['k']
    def send(r,f):
        observation=history(r.h,f,k)[None]
        return engine(observation,r.weights[None],r.noise_w)[0]
    r=dev[0]
    for f in np.resize(r.frames,a.warmups):
        send(r,f)
    setup=perf_counter()-started
    keys,times,beams,wsr,held=[],[],[],[],[]
    for r in dev:
        first=None
        for f in r.frames:
            before=perf_counter()
            beam=send(r,f)
            times.append(1000*(perf_counter()-before))
            keys.append((r.map_id,r.route_id,int(f)))
            beams.append(beam)
            if first is None:
                first=beam
            truth=r.h[f:f+1]
            wsr.append(score_physical(truth,beam[None],r.weights,r.noise_w)[1][0])
            held.append(score_physical(truth,first[None],r.weights,r.noise_w)[1][0])
            if a.limit and len(keys)>=a.limit:
                break
        if a.limit and len(keys)>=a.limit:
            break
    key=np.asarray(keys)
    times=np.asarray(times)
    tag=spec['head'] if a.role=='method' else spec['solver']
    source=spec['model_folder'] if a.role=='method' else spec['posterior_folder']
    root=OUT/'confirmation'/Path(source).name/f"{tag}-d{spec.get('draws',0)}-s{spec['steps']}-multi{int(spec.get('multiple',False))}"
    folder=root/('probe' if a.limit else 'full')/(f'seed-{seed}' if a.role=='method' else 'control')
    folder.mkdir(parents=True,exist_ok=True)
    row=dict(protocol=PROTOCOL_ID,role=a.role,spec=spec,seed=seed,calls=len(key),warmups=a.warmups,
             setup_and_warmup_s=setup,torch_threads=torch.get_num_threads(),torch=str(torch.__version__),
             gpu=torch.cuda.get_device_name(),source_sha256=file_digest(Path(__file__)),
             engine_sha256=file_digest(Path(confirmation_engine.__file__)),
             scope='host K-frame copy, actual confirmation_engine policy, host physical beam ready',
             p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
             p99_ms=float(np.percentile(times,99)),on_time_calls=int((times<=12).sum()),
             on_time_rate=float((times<=12).mean()),route_first=aggregate(key[:,0],key[:,1],np.asarray(held)),
             **aggregate(key[:,0],key[:,1],np.asarray(wsr)))
    if a.role=='method':
        row['checkpoint_sha256']=file_digest(ROOT/source/f'seed-{seed}'/'checkpoint.pt')
        if tag=='ranked':
            row['ranker_sha256']=file_digest(ROOT/spec['rank_folder']/f'seed-{seed}'/'ranker.pt')
    if a.reference:
        archived=Path(a.reference.format(seed=seed))
        with np.load(archived,allow_pickle=False) as ref:
            ft='frame' if 'frame' in ref.files else 'send_frame'
            ids=np.column_stack([ref[t] for t in ('map_id','route',ft)])
            np.testing.assert_array_equal(key,ids[:len(key)])
            diffs=np.asarray(wsr)-ref['wsr'][:len(key)]
        row['reference_sha256']=file_digest(archived)
        row['wsr_delta_vs_archived_mean']=float(diffs.mean())
        row['wsr_absolute_delta_vs_archived_mean']=float(abs(diffs).mean())
        row['wsr_absolute_delta_vs_archived_max']=float(abs(diffs).max())
    save_npz(folder/'frames.npz',keys=key,beam=beams,wsr=wsr,first_beam_wsr=held,latency_ms=times)
    write_json(folder/'summary.json',row)
    print(source,tag,seed,len(wsr),row['mean_wsr_bit_s_hz'],row['p50_ms'],row['p95_ms'],
          row['p99_ms'],row['on_time_calls'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path)
    p.add_argument('--role',choices=['method','control'],default='method')
    p.add_argument('--reference',help='optional archived frame scores, use {seed} for the seed index')
    p.add_argument('--model-folder')
    p.add_argument('--rank-folder')
    p.add_argument('--head',choices=['ranked','protected','native'],default='ranked')
    p.add_argument('--k',type=int)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--draws',type=int,default=32)
    p.add_argument('--multiple',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--warmups',type=int,default=24)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    torch.set_num_threads(1)
    spec=spec_for(a)
    for seed in a.seeds if a.role=='method' else [None]:
        run(a,spec,seed)
