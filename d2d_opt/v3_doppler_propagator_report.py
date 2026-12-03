"""Independently score long dual-axis WMMSE and the registered candidates on common development frames."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .propagator_solve import CTRL, OUT as PROPAGATOR
from .v3_doppler_propagator_long import OUT, read
from .v3_doppler_tail_report import average_maps


def expected(cases, beams, weights):
    unit_beams = beams / np.sqrt(TX_POWER)
    received = np.abs(np.einsum('bsrtp,btp->bsrt',cases,unit_beams,optimize=True))**2
    idx = np.arange(8)
    desired = received[:,:,idx,idx].copy()
    received[:,:,idx,idx] = 0
    return (np.log2(1 + desired/(1 + received.sum(-1)))*weights[:,None]).sum(-1).mean(1)


def report(terminal):
    marks = [mark for mark in (256,1024,2048,4096) if mark <= terminal]
    routes = load_routes('dev')
    ids = np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    actual = np.concatenate([r.h[r.frames] for r in routes])
    noise = np.concatenate([np.full(len(r.frames),r.noise_w) for r in routes])
    wt = np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in routes])
    real_maps, model_maps, summaries = {}, {}, []
    hashes = {}
    for seed in (0,1,2):
        folder = OUT/f'seed-{seed}'
        parent = PROPAGATOR if seed == 0 else PROPAGATOR/f'seed-{seed}'
        summary = read(folder/'summary.json')
        cfg = read(PROPAGATOR/'fit.json')
        with np.load(CTRL.parent/f'seed-{seed}/posterior.npz') as data:
            np.testing.assert_array_equal(ids,data['ids'])
            old, weights = data['samples'], data['weights']
        with np.load(parent/'dev-centers.npz') as data:
            np.testing.assert_array_equal(ids,data['ids'])
            delta = data[cfg['selected']]-data['base']
        cases = old + delta[:,None]
        del old
        reconstructed = hashlib.sha256(np.ascontiguousarray(cases).view(np.uint8)).hexdigest()
        if reconstructed != summary['draws_sha256']:
            raise ValueError('Independent reconstructed posterior differs')
        candidate_file=parent/'dev-scenarios-corrected.npz'
        hashes[candidate_file.relative_to(ROOT).as_posix()]=file_digest(candidate_file)
        sr = read(parent/'dev-scenarios-corrected.json')
        if sr['candidates']!=402 or sr['shortlist']!=54 or sr['frames']!=len(ids):
            raise ValueError('Candidate bank differs')
        summaries.append(dict(costs=summary['costs'],convergence=summary['convergence'],
            posterior_sha256=reconstructed,original_256_wall_seconds=read(parent/'dev-wmmse.json')['seconds'],
            prepare_seconds=summary['initial_preparation_seconds'],max_candidate_posterior_discrepancy=sr['max_sample_replay_error']))
        def record(bank,key,values):
            score=aggregate(ids[:,0],ids[:,1],values)['map_wsr']
            bank.setdefault(key,[]).append(score)
            return score
        with np.load(candidate_file) as cand:
            np.testing.assert_array_equal(ids,cand['ids'])
            for key in ('empirical','calibrated','mixed','all-upper','shortlist-upper','scenarios-upper'):
                issued=key+'_beam' in cand.files
                if issued:
                    beam=cand[key+'_beam']
                    rates=score_physical(actual,beam,wt,noise)[1]
                    np.testing.assert_allclose(rates,cand[key+'_wsr'],rtol=1e-10,atol=1e-8)
                    record(model_maps,key,expected(cases,beam,weights))
                else:
                    rates=cand[key+'_wsr']
                m=record(real_maps,key,rates)
                np.testing.assert_allclose(list(m.values()),list(sr['rows'][key]['new']['map_wsr'].values()),rtol=1e-12)
        for mark in marks:
            file = folder/f'{mark}.npz'
            hashes[file.relative_to(ROOT).as_posix()]=file_digest(file)
            if summary['output_sha256'][str(mark)] != hashes[file.relative_to(ROOT).as_posix()]:
                raise ValueError('Stored WMMSE beam array differs from receipt')
            with np.load(file) as data:
                np.testing.assert_array_equal(ids,np.column_stack([data[k] for k in ('map_id','route','frame')]))
                rates=score_physical(actual,data['beam'],wt,noise)[1]
                condition=expected(cases,data['beam'],weights)
                np.testing.assert_allclose(rates,data['wsr'],rtol=1e-10,atol=1e-8)
                np.testing.assert_allclose(condition,data['conditional'],rtol=2e-10,atol=1e-8)
            record(real_maps,str(mark),rates)
            record(model_maps,str(mark),condition)
    means = {key:average_maps(scores) for key,scores in real_maps.items()}
    conditional_baselines = {key:average_maps(scores) for key,scores in model_maps.items()}
    absolute = {k:float(np.mean(list(v.values()))) for k,v in means.items()}
    best = str(max(marks,key=lambda k:absolute[str(k)]))
    threshold = {k:1.03*v for k,v in means[best].items()}
    policies=('mixed','empirical','calibrated')
    result=dict(panel='development',frames=624,maps=8,seeds=[0,1,2],steps=marks,
        absolute=absolute,model_conditional_absolute={k:float(np.mean(list(v.values()))) for k,v in conditional_baselines.items()},
        best_control=best,real_seed_map=real_maps,conditional_seed_map=model_maps,
        increments={b:paired_maps(real_maps[str(b)],means[str(a)]) for a,b in zip(marks[:-1],marks[1:])},
        same_posterior_conditional={k:paired_maps(model_maps[k],conditional_baselines[best]) for k in policies},
        actual_vs_best={k:paired_maps(real_maps[k],means[best]) for k in (*policies,'all-upper','shortlist-upper','scenarios-upper')},
        mixed_vs_budget={step:paired_maps(real_maps['mixed'],means[str(step)]) for step in marks},
        target=1.03*absolute[best],oracle_minus_target=paired_maps(real_maps['all-upper'],threshold),
        shortlist_minus_target=paired_maps(real_maps['shortlist-upper'],threshold),
        source_sha256=hashes,solver=summaries,
        conditions='Condition values compare every issued beam on exactly the same 64 corrected normalized draws and decoded weights. The native empirical candidate selector uses the odd 32 draws and the mixed selector also uses alternate and learned scores.',
        estimates='Causal beam WSR is independently rescored against real CSI. Oracle values are archived per-frame retrospective maxima. Average frames per route and routes per map, then seeds within each map. 50,000 whole-development-map resamples.')
    write_json(OUT/f'paired-{terminal}.json',result)
    for name in ('v3_doppler_propagator_long.py','v3_doppler_propagator_report.py'):
        dest=OUT/'sources/d2d_opt'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        content=(Path(__file__).parent/name).read_bytes()
        if dest.exists() and dest.read_bytes()!=content:
            raise FileExistsError(dest)
        if not dest.exists():
            dest.write_bytes(content)
    print(best,absolute[best],result['actual_vs_best']['mixed']['difference'],result['oracle_minus_target']['difference'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--terminal',type=int,choices=(1024,2048,4096),required=True)
    report(p.parse_args().terminal)
