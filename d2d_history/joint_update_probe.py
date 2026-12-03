"""Exploratory K8 development probe. No held-out CSI, retraining, or restart selection."""
import json
import numpy as np

from d2d_beamforming.compare_dev import aggregate
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from .baseline_solver import draws, sphere, unit, solve
from .data import PROTOCOL_ID, load_routes
from .rescore import RESULTS
from .statistics import paired_maps

STEPS = (0, 1, 2, 4, 8, 16)
IDS = np.arange(8)


def updates(mean, cov, weights, model_beams, count):
    """Five independent starts. Expose each trajectory rather than choosing the best."""
    h = draws(mean, cov, count)
    n = len(mean)
    direct = mean[:, IDS, IDS].conj()
    cross = mean.copy()
    cross[:, IDS, IDS] = 0.
    leakage = np.einsum("brjp,brjq->bjpq", cross.conj(), cross)
    reg = np.linalg.solve(leakage + np.eye(4), direct[..., None])[..., 0]
    w = unit(np.stack([direct, reg, *model_beams], axis=1))
    h_by_tx = h.transpose(0,3,1,2,4).reshape(n,8,count*8,4)
    matched = h[:,:,IDS,IDS].conj().transpose(0,2,1,3)
    gram = (h[..., :,None].conj()*h[...,None,:]).reshape(n,count*8,-1)

    def evaluate(beam):
        response = h_by_tx @ beam.transpose(0,2,3,1)
        response = response.reshape(n,8,count,8,5).transpose(0,4,2,3,1)
        desired = response.diagonal(axis1=-2,axis2=-1)
        signal = abs(desired)**2
        power = abs(response)**2
        power[...,IDS,IDS] = 0
        denom = 1 + power.sum(-1)
        value = (weights*np.log1p(signal/denom)).sum(-1).mean(-1)/np.log(2.)
        price = weights*signal/(denom*(denom+signal))
        return value, price, weights*desired/denom

    for step in range(max(STEPS)+1):
        value, price, drive = evaluate(w)
        if step in STEPS:
            yield step, w*np.sqrt(TX_POWER), value
        if step==max(STEPS):
            break
        a = (price.reshape(n,5,-1) @ gram / count).reshape(n,5,8,4,4)
        b = (drive.transpose(0,3,1,2) @ matched).transpose(0,2,1,3)/count
        candidate = sphere(a,b)
        trial = unit(3*candidate - 2*w)
        # The conditional expected rate of each start alone decides its step.
        for next_beam in (candidate, trial):
            score = evaluate(next_beam)[0]
            w = np.where((score>value)[...,None,None], next_beam,w)
            value = np.maximum(value, score)


def main():
    manifest = json.loads((RESULTS/'development-manifest.json').read_bytes())
    folder = RESULTS/'baseline/k8'
    posterior = folder/'dev-posterior.npz'
    meta = json.loads((folder/'summary.json').read_bytes())
    assert file_digest(posterior)==meta['posterior_sha256']
    with np.load(posterior) as data:
        keys = list(zip(data['map_id'],data['route'],data['frame'],strict=True))
        mean, cov = data['mean'],data['covariance']
    models = []
    for s in range(3):
        path = RESULTS/'model'/manifest['selected']/f'seed-{s}'/'frames.npz'
        assert file_digest(path)==manifest['seeds'][s]['frame_archive_sha256']
        with np.load(path) as run:
            assert keys==list(zip(run['map_id'],run['route'],run['send_frame'],strict=True))
            models.append(run['beam'].astype(np.complex128))
    routes = load_routes('dev')
    assert keys==[(r.map_id,r.route_id,f) for r in routes for f in r.frames]
    output = dict(protocol=PROTOCOL_ID, model=manifest['selected'], posterior_sha256=file_digest(posterior),
                  starts=['MRT','regularized_leakage','model0','model1','model2'], rows=[])
    for count in (1,64):
        stats = {step:[{} for _ in range(5)] for step in STEPS}
        offset = 0
        for r in routes:
            idx = slice(offset,offset+len(r.frames))
            factor = TX_POWER/r.noise_w
            mu = mean[idx]*np.sqrt(factor)
            err = cov[idx]*factor if count>1 else np.zeros_like(cov[idx])
            initial = [w[idx] for w in models]
            for step, beams, values in updates(mu,err,r.weights,initial,count):
                if step==4 and offset==0:
                    ref = solve(mu[:3],err[:3],np.tile(r.weights,(3,1)),count=count,steps=4,
                                random_starts=0,extra_start=initial[0][:3],fixed_steps=True)[1]
                    np.testing.assert_allclose(ref,values[:3,:3].max(1),atol=1e-6,rtol=1e-6)
                for arm in range(5):
                    score = score_physical(r.h[r.frames],beams[:,arm],r.weights,r.noise_w)[1]
                    stats[step][arm][r.map_id,r.route_id]=float(score.mean())
            offset += len(r.frames)
        for step in STEPS:
            scores = [aggregate(a) for a in stats[step]]
            by_map = [s['map_wsr'] for s in scores]
            paired = paired_maps(by_map[2:],by_map[1])
            strong = paired_maps(by_map[2:],meta['map_wsr'])
            row = dict(draws=count,steps=step,arm_scores=scores,model_minus_regularized=paired,
                       model_minus_strong=strong)
            output['rows'].append(row)
            print(count,step,paired['model'],paired['baseline'],scores[0]['mean_wsr_bit_s_hz'],flush=True)
    (RESULTS/'joint-update-probe.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
