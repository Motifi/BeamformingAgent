"""Audit the sparse analytic input and score the paired LFM-context/identity-context development ablation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps


BASE=ROOT/'results/optimization-v2'
V3=ROOT/'results/optimization-v3'
OUT=V3/'identity-chain/blend'
FULL='hidden-multiscale-implicit-t1024-k24'
IDENTITY='hidden-multiscale-implicit-identity-t1024-k24'


def read(path):
    return json.loads(path.read_bytes())


def mean_maps(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]}


def audit():
    OUT.mkdir(parents=True,exist_ok=True)
    result={}
    for s in range(3):
        models=[BASE/'learned'/model/f'seed-{s}' for model in (FULL,IDENTITY)]
        decoded=[BASE/('rank-transfer-'+model)/f'seed-{s}' for model in (FULL,IDENTITY)]
        configs=[read(m/'config.json') for m in models]
        fit=[read(m/'metrics.json') for m in models]
        for k in ('trainable_parameters','seed','source_sha256','calibration_sha256','history','protocol'):
            if configs[0][k]!=configs[1][k]:
                raise ValueError(f'Encoder configurations differ at {k}')
        args=[c['arguments'] for c in configs]
        if [a['context'] for a in args]!=['lfm','identity']:
            raise ValueError('Unexpected contexts')
        for key in set(args[0])|set(args[1]):
            if key not in ('context','name','dev_marks') and args[0].get(key)!=args[1].get(key):
                raise ValueError(f'Unequal training arguments at {key}')
        for k in ('unique_train_frames','train_draws'):
            if fit[0][k]!=fit[1][k]:
                raise ValueError('Unequal actual training coverage')
        receipts=[read(m/'decode-audit.json') for m in decoded]
        for folder,r in zip(models,receipts,strict=True):
            if file_digest(folder/'checkpoint.pt')!=r['checkpoint_sha256']:
                raise ValueError(f'Changed checkpoint: {folder}')
        files=[d/'hidden-decoded.npz' for d in decoded]
        fields={}
        with np.load(files[0]) as a,np.load(files[1]) as b:
            for k in ('ids','history_norm','weights','mean_norm','cov_norm'):
                x=np.ascontiguousarray(a[k]);y=np.ascontiguousarray(b[k])
                if x.shape!=y.shape or x.dtype!=y.dtype:
                    raise ValueError(f'Decoded shape or dtype differs: {k}')
                bx=x.view(np.uint8);by=y.view(np.uint8)
                matched=bool(np.array_equal(bx,by))
                if k in ('ids','history_norm','weights') and not matched:
                    raise ValueError(f'Analytic input differs byte-for-byte: {s} {k}')
                fields[k]=dict(shape=list(x.shape),dtype=x.dtype.str,byte_equal=matched,
                    full_sha256=hashlib.sha256(bx).hexdigest(),identity_sha256=hashlib.sha256(by).hexdigest(),
                    max_abs_difference=float(np.max(np.abs(x-y))))
        paths=[V3/f'doppler/scenario-control/extended/seed-{s}/winner-1024.npz',
               V3/f'doppler/scenario-control/seed-{s}/posterior.npz',V3/f'joint-calibration/s8-t512/seed-{s}/model.pt',
               BASE/f'rate-rank-latest24/s512-stride4/seed-{s}/ranker.pt']
        result[s]=dict(decoded=fields,steps=args[0]['steps'],batch=args[0]['batch'],
            train_draws=fit[0]['train_draws'],distinct_training_frames=fit[0]['unique_train_frames'],
            parameters=configs[0]['trainable_parameters'],checkpoint_sha256=[r['checkpoint_sha256'] for r in receipts],
            max_abs_over_one_plus_input_magnitude=[r['max_abs_over_one_plus_input_magnitude'] for r in receipts],
            shared_input_sha256={p.relative_to(ROOT).as_posix():file_digest(p) for p in paths})
    write_json(OUT/'analytic-input-audit.json',dict(seeds=result,source={p.name:file_digest(p) for p in
        [Path(__file__),ROOT/'d2d_opt/v3_beam_blend.py',ROOT/'d2d_opt/v3_identity_chain.py']},
        definition='Compare contiguous raw bytes of each archived array including signed zero, after matching dtype and shape.'))
    return result


def report():
    audited=audit()
    routes=load_routes('dev')
    ids=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    truth=np.concatenate([r.h[r.frames] for r in routes])
    weights=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    noise=np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    rows={};hashes={};max_rescore=0.;costs=[]
    for seed in range(3):
        paths=[V3/f'beam-blend/seed-{seed}',OUT/f'seed-{seed}']
        meta=[read(p/'summary.json') for p in paths]
        upstream=read(V3/f'identity-chain/seed-{seed}/summary.json')
        if upstream['frames']!=len(ids) or not upstream['raw_identity_decoder_exact']:
            raise ValueError('Identity raw history replay incomplete')
        if meta[0]['candidates']!=meta[1]['candidates'] or not meta[1]['identity']:
            raise ValueError('Candidate budgets or identity flag differ')
        costs.append(dict(full=meta[0]['seconds'],identity=meta[1]['seconds'],upstream_identity=upstream['seconds'],
                          upstream_identity_prepare=read(V3/f'identity-chain/seed-{seed}/preparation.json')['elapsed']))
        for key in ('wmmse-endpoint','model-endpoint','midpoint','learned','learned-polished','matched-wmmse','upper'):
            records=rows.setdefault(key,[[],[]])
            stored=[]
            for branch,folder in enumerate(paths):
                if key=='upper':
                    m=meta[branch]['rows'][key]['map_wsr']
                else:
                    f=folder/(key+'.npz')
                    with np.load(f) as data:
                        np.testing.assert_array_equal(ids,np.stack([data[x] for x in ('map_id','route','frame')],-1))
                        beam=data['beam']
                        rates=score_physical(truth,beam,weights,noise)[1]
                        err=float(np.abs(rates-data['wsr']).max());max_rescore=max(err,max_rescore)
                        np.testing.assert_allclose(rates,data['wsr'],rtol=1e-10,atol=1e-8)
                    m=aggregate(ids[:,0],ids[:,1],rates)['map_wsr']
                    np.testing.assert_allclose(list(m.values()),list(meta[branch]['rows'][key]['map_wsr'].values()),rtol=1e-12)
                    hashes[f.relative_to(ROOT).as_posix()]=file_digest(f)
                    if key=='wmmse-endpoint':stored.append(np.ascontiguousarray(beam).view(np.uint8))
                records[branch].append(m)
            if key=='wmmse-endpoint':
                np.testing.assert_array_equal(stored[0],stored[1])
    output={}
    for key,(full,identity) in rows.items():
        output[key]=dict(full_seed_maps=full,identity_seed_maps=identity,
            paired=paired_maps(full,mean_maps(identity)),identity_seeds=[np.mean(list(r.values())) for r in identity],
            seed_paired=[paired_maps([f],i) for f,i in zip(full,identity,strict=True)])
    write_json(OUT/'paired.json',dict(split='dev',frames=len(ids),seeds=[0,1,2],analytical_arrays_match_all=True,
        raw_identity_encoder_replay=True,original_wmmse_endpoint_beams_byte_equal=True,max_abs_wsr_replay_error=max_rescore,
        primary='learned-polished',rows=output,computation_seconds=costs,hashes=hashes,
        audit_sha256=file_digest(OUT/'analytic-input-audit.json'),
        notes='Identical original WMMSE endpoint, posterior and downstream scoring and refinement recipe. The learned model endpoint and resulting candidate beams are independently regenerated, so physical candidates can differ.'))
    p=output['learned-polished']['paired']
    print('full',p['model'],'identity',p['baseline'],'difference',p['difference'],'ci95',p['ci95'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-only',action='store_true')
    if p.parse_args().audit_only:
        audit()
    else:
        report()
