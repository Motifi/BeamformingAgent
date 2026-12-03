"""Test weak spatial modes using the actual last hidden-state readout on development CSI."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .portfolio import ConditionalObjective
from .predict_doppler import predict
from .rate_rank import Ranker, candidates, projections, proposals, rate, rx_features
from .v3_spatial_modes import predict_modes, phase_align


BASE = ROOT/'results/optimization-v2'
OUT = ROOT/'results/optimization-v3/spatial-modes'
MODEL = 'hidden-multiscale-implicit-t1024-k24'


def candidate_inputs(history, beams):
    unit = beams / np.sqrt(TX_POWER)
    recent = predict(history[:, -8:], ('fb', 5, .0001))
    short = predict(history[:, -4:], ('fb', 3, 1e-7))
    previous = predict(history[:, -8:-1], ('fb', 4, 1e-5))
    fixed = [rx_features(projections(h, unit)) for h in (recent, short, history[:, -1], history[:, -2], history[:, -4])]
    backtest = rx_features(projections(previous, unit)) - fixed[2]
    return unit, fixed, backtest


def score_set(inputs, mean, covariance, weights, ranker):
    unit, fixed, backtest = inputs
    power = projections(mean, unit)
    cross = np.einsum('bkti,brtij,bktj->bkrt', unit.conj(), covariance, unit, optimize=True).real.clip(0)
    objective = ConditionalObjective(mean, covariance, weights, 32)
    rates = np.stack([rate(projections(h, unit)) for h in objective.h.transpose(1, 0, 2, 3, 4)])
    expected = rates.mean(0)
    quantiles = np.quantile(rates, [.1, .9], axis=0)
    spread = np.stack([expected, rates.std(0), *quantiles], axis=-1)
    columns = [rx_features(power), *fixed, rx_features(cross), rx_features(power + cross), backtest, spread]
    with torch.inference_mode():
        learned = ranker(torch.tensor(np.concatenate(columns, axis=-1), dtype=torch.float32),
                         torch.tensor(expected, dtype=torch.float32)).numpy()
    return (learned * weights[:, None]).sum(-1)


def make_decisions(history, mean, covariance, weights, ranker):
    old, features, expected = candidates(history, weights, TX_POWER, None, None, False,
                                         decoded=(mean, covariance), steps=8, n_draws=32, alternatives=True)
    with torch.inference_mode():
        old_scores = (ranker(torch.from_numpy(features), torch.from_numpy(expected)).numpy()*weights[:,None]).sum(-1)
    spatial = phase_align(predict_modes(history), mean)
    blend = .5 * (mean + spatial)
    beams = [old]
    for proposed_mean, risk in ((spatial, 1.), (blend, 1.), (spatial, .20)):
        beams.append(proposals(proposed_mean, covariance*risk, weights, 32, 8)[1])
    beams = np.concatenate(beams, axis=1)
    inputs = candidate_inputs(history, beams)
    original = score_set(inputs, mean, covariance, weights, ranker)
    np.testing.assert_allclose(original[:, :old.shape[1]], old_scores, rtol=4e-6, atol=1e-5)
    alternative = score_set(inputs, spatial, covariance, weights, ranker)
    mixed_score = .5 * (original + alternative)
    n = old.shape[1]
    choices = dict(original=old_scores.argmax(1), expanded_original=original.argmax(1),
                   expanded_spatial=alternative.argmax(1), expanded_mixture=mixed_score.argmax(1),
                   fixed_old_mixture=mixed_score[:, :n].argmax(1), only_new=mixed_score[:, n:].argmax(1)+n)
    return beams, choices, n


def run(seed):
    started=perf_counter()
    torch.set_num_threads(1)
    frozen=BASE/('rank-transfer-'+MODEL)/f'seed-{seed}'
    data_file=frozen/'hidden-decoded.npz'
    with np.load(data_file, allow_pickle=False) as state:
        data={k:state[k] for k in state}
    rankfile=BASE/f'rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt'
    net=Ranker(58).eval()
    net.load_state_dict(torch.load(rankfile, weights_only=True, map_location='cpu'))
    dev=load_routes('dev')
    out=OUT/f'seed-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    wsr, selected, selections = {}, {}, {}
    start=0
    for route in dev:
        for frames in np.array_split(route.frames,5):
            part=slice(start, start+len(frames))
            start=part.stop
            np.testing.assert_array_equal(data['ids'][part],[(route.map_id,route.route_id,f) for f in frames])
            beams, choices, old_count=make_decisions(data['history_norm'][part], data['mean_norm'][part].astype(complex),
                                      data['cov_norm'][part].astype(complex),data['weights'][part].astype(float),net)
            np.testing.assert_allclose((abs(beams)**2).sum(-1), TX_POWER, atol=1e-10, rtol=3e-5)
            # The decisions and full candidate list above are already fixed before reading H[f].
            truth=route.h[frames].astype(complex)
            all_rates=rate(projections(truth,beams)/route.noise_w)
            true_scores=(all_rates * route.weights).sum(-1)
            for tag,index in choices.items():
                beam=beams[np.arange(len(frames)), index]
                physical=score_physical(truth,beam,route.weights,route.noise_w)[1]
                np.testing.assert_allclose(physical,true_scores[np.arange(len(frames)),index],rtol=1e-11)
                selected.setdefault(tag,[]).append(beam)
                selections.setdefault(tag,[]).append(index)
                wsr.setdefault(tag,[]).append(physical)
            for tag,values in [('old_upper',true_scores[:,:old_count]),('new_upper',true_scores[:,old_count:]),('union_upper',true_scores)]:
                wsr.setdefault(tag,[]).append(values.max(1))
    key=data['ids']
    assert len(key)==start==624
    records={tag:aggregate(*key[:,:2].T,np.concatenate(scores)) for tag,scores in wsr.items()}
    reference=json.loads((frozen/'n32-s8-multiple-matched/summary.json').read_bytes())
    np.testing.assert_allclose(records['original']['mean_wsr_bit_s_hz'],reference['ranked']['mean_wsr_bit_s_hz'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(records['old_upper']['mean_wsr_bit_s_hz'],reference['post_scoring_candidate_upper_bound']['mean_wsr_bit_s_hz'],atol=1e-8,rtol=0)
    for tag,outputs in selected.items():
        save_npz(out/f'{tag}.npz',map_id=key[:,0],route=key[:,1],frame=key[:,2],beam=np.concatenate(outputs),
                 wsr=np.concatenate(wsr[tag]),choice=np.concatenate(selections[tag]))
    ctrl=json.loads((BASE/'confirmation/lock.json').read_bytes())['development_paired']
    control_maps={m:reference['ranked']['map_wsr'][m] for m in records['original']['map_wsr']}
    review=json.loads((BASE/'dev-review.json').read_bytes())
    baseline=review['controls']['24'][review['best_control']['24']]['maps']
    assert abs(np.mean(list(baseline.values()))-ctrl['baseline'])<1e-10
    report=dict(seed=seed,frames=len(key),old_count=old_count,expanded_count=beams.shape[1],
                inputs_sha256=file_digest(data_file),ranker_sha256=file_digest(rankfile),
                comparison={k:paired_maps([v['map_wsr']],baseline) for k,v in records.items()},
                vs_previous={k:paired_maps([v['map_wsr']],control_maps) for k,v in records.items()},
                seconds=perf_counter()-started,scores=records,
                implementation='K24 final hidden-state readout. Four temporal AR fits per observed spatial eigenmode. Three new proposal families, each with 14 starts, 32 draws, 8 steps. Offline true WSR upper only for fixed list.')
    write_json(out/'summary.json',report)
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in records.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    for seed in parser.parse_args().seeds:
        run(seed)
