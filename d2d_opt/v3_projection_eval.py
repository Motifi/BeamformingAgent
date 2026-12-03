"""Pair learned projected-power ranking on the same direction proposals as the joint posterior."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_projection_data import OUT, link_features
from .v3_projection_train import ProjectedRate
from .v3_spatial_eval import BASE, MODEL


def run(seed, stride, steps):
    started=perf_counter()
    folder=OUT/f's{stride}-t{steps}'/f'seed-{seed}'
    state=folder/'ranker.pt'
    ck=torch.load(state,map_location='cpu',weights_only=True)
    model=ProjectedRate(ck['channels']).eval()
    model.load_state_dict(ck['weights'])
    direction=OUT.parent/'directions'/f'seed-{seed}'
    source=direction/'candidate-beams.npz'
    with np.load(source,allow_pickle=False) as z:
        beams=z['beam'] if 'beam' in z else z['beams']
        ids=z['ids']
    with np.load(direction/'dev-candidates.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(ids,z['ids'])
        prior_scores=z['causal_scores'][:,:,list(z['score_order']).index('combined')]
    with np.load(BASE/('rank-transfer-'+MODEL)/f'seed-{seed}/hidden-decoded.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(ids,z['ids'])
        history,mean,cov,weights=(z[k] for k in ('history_norm','mean_norm','cov_norm','weights'))
    assert len(ids)==624 and beams.shape==(len(ids),76,8,4)
    torch.set_num_threads(2)
    result=[]
    for start in range(0,len(ids),4):
        part=slice(start,start+4)
        inputs,base=link_features(history[part],mean[part].astype(complex),cov[part].astype(complex),beams[part])
        with torch.inference_mode():
            predicted,_=model(torch.from_numpy(inputs),torch.from_numpy(base))
            result.append((predicted.numpy()*weights[part,None]).sum(-1))
    learned=np.concatenate(result)
    choices={'prior':prior_scores.argmax(1),'learned':learned.argmax(1)}
    for fraction in (.25,.5,.75):
        choices[f'mixture-{fraction}']=((1-fraction)*prior_scores+fraction*learned).argmax(1)
    # No calibration or choice above reads scoring CSI or archived oracle scores.
    routes=load_routes('dev')
    keys=np.array([(r.map_id,r.route_id,f) for r in routes for f in r.frames])
    np.testing.assert_array_equal(ids,keys)
    data=json.loads((direction/'development.json').read_bytes())['scores']['union_combined']
    review=json.loads((BASE/'dev-review.json').read_bytes())
    baseline=review['controls']['24'][review['best_control']['24']]['maps']
    report={}
    out=folder/'dev-direction'
    out.mkdir(exist_ok=True)
    for tag,indices in choices.items():
        selected=beams[np.arange(len(beams)),indices]
        wsr=[];start=0
        for r in routes:
            end=start+len(r.frames)
            wsr.extend(score_physical(r.h[r.frames],selected[start:end],r.weights,r.noise_w)[1])
            start=end
        wsr=np.asarray(wsr)
        record=aggregate(*ids[:,:2].T,wsr)
        report[tag]=dict(score=record,paired_prior=paired_maps([record['map_wsr']],data['map_wsr']),
                         paired_v2_control=paired_maps([record['map_wsr']],baseline))
        save_npz(out/f'{tag}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],choice=indices,beam=selected,wsr=wsr)
    # Tie scoring in the source used float64 while its saved per-candidate scores are float32.
    np.testing.assert_allclose(report['prior']['score']['mean_wsr_bit_s_hz'],data['mean_wsr_bit_s_hz'],atol=1e-4,rtol=0)
    save_npz(out/'predictions.npz',ids=ids,learned=learned,prior=prior_scores)
    write_json(out/'summary.json',dict(seed=seed,frames=len(ids),candidates=beams.shape[1],
              ranker=file_digest(state),beams=file_digest(source),seconds=perf_counter()-started,methods=report))
    print(seed,{tag:row['score']['mean_wsr_bit_s_hz'] for tag,row in report.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--stride',type=int,default=8)
    parser.add_argument('--steps',type=int,default=512)
    args=parser.parse_args()
    for seed in args.seeds:run(seed,args.stride,args.steps)
