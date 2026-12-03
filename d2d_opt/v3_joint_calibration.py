"""Calibrate beam-specific interference power on candidates from the train-fitted joint posterior."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .portfolio import conventional
from .v3_direction_api import JointDirections
from .v3_direction_eval import objective,candidate_sets
from .v3_projection_data import link_features, labels
from .v3_spatial_eval import BASE


OUT=BASE.parent/'optimization-v3'/'joint-calibration'
PROPOSALS=OUT.parent/'directions'


def packed_inputs(history, point, errors, weights, beams):
    samples=point[:,None]+errors[:,1::4]
    _,_,cov=objective(samples,weights)
    feat,base=link_features(history,point,cov,beams)
    projected=np.einsum('bsrtp,bctp->bcsrt',samples,beams/np.sqrt(TX_POWER),optimize=True)
    log_power=np.log1p(abs(projected)**2)
    summary=np.stack([log_power.mean(2),log_power.std(2),*np.quantile(log_power,[.1,.5,.9],axis=2)],axis=-1)
    return np.concatenate([feat,summary.astype(np.float16)],axis=-1),log_power.astype(np.float16)


def training_bank(stride):
    started=perf_counter()
    # Fold-independent route innovations: a query never retrieves another frame of its own map.
    # The point predictor was fit on training maps, like the v2 ranker's train-fitted posterior.
    joint=JointDirections(0)
    output=OUT/f'train-s{stride}'
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(8473)
    total=0
    for r in load_routes('train'):
        frames=r.frames[::stride]
        x=batch(r,24,frames)
        weights=np.tile(r.weights,(len(x),1))
        scale=np.sqrt(TX_POWER/r.noise_w)
        point,errors=joint.posterior(x,exclude_train_map=r.map_id)
        point=point*scale; errors=errors*scale
        anchors=conventional(point)*np.sqrt(TX_POWER)
        pool,_=candidate_sets(point,errors,weights,anchors)
        # Include hard comparisons between good starts and a broad sample of other positions.
        scorer=objective(point[:,None]+errors[:,1::2],weights)[0]
        scores=scorer.evaluate(pool/np.sqrt(TX_POWER),False)
        order=np.argsort(-scores,axis=1)
        keep=np.concatenate([order[:,:12],np.stack([rng.choice(row[12:],12,replace=False) for row in order])],axis=1)
        beams=pool[np.arange(len(pool))[:,None],keep]
        feat,draws=packed_inputs(x*scale,point,errors,weights,beams)
        powers,rates=labels(r.h[frames].astype(complex)*scale,beams)
        save_npz(output/f'{r.map_id}-{r.route_id}.npz',features=feat,draws=draws,powers=powers,
                 rates=rates,weights=weights.astype(np.float32),frames=frames)
        total+=len(x)
        if total%200==0:print('Joint ranking training frames',total,flush=True)
    write_json(output/'summary.json',dict(frames=total,elapsed=perf_counter()-started,candidates=24,
              training_maps=160,excluded_retrieval='whole query map',innovation_samples=16,
              ranking_supervision='Physical future link powers and receiver rates on already fixed candidate beams.'))


class CalibratedRate(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.encoding=nn.Sequential(nn.Linear(channels+1,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.calibration=nn.Linear(24,2)
        self.receiver=nn.Sequential(nn.Linear(24*3+2,32),nn.SiLU(),nn.Linear(32,1))
        for head in (self.calibration,self.receiver[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer('direct',torch.eye(8,dtype=torch.bool))

    def link_distribution(self,features,log_power):
        diagonal=self.direct.expand_as(log_power[:,:,0]).float()
        code=self.encoding(torch.cat([features.float()/4,diagonal[...,None]],axis=-1))
        shift,stretch=self.calibration(code).unbind(-1)
        center=log_power.float().mean(2,keepdim=True)
        adjusted=center+(log_power.float()-center)*torch.exp(.7*torch.tanh(stretch.unsqueeze(2)))
        adjusted=(adjusted+2*torch.tanh(shift.unsqueeze(2))).clamp(0,25)
        return adjusted,code

    def forward(self,features,log_power):
        adjusted,code=self.link_distribution(features,log_power)
        power=torch.expm1(adjusted)
        signal=power.diagonal(dim1=-2,dim2=-1)
        interference=power.masked_fill(self.direct,0).sum(-1)
        rates=torch.log1p(signal/(1+interference))/np.log(2.)
        mean=rates.mean(2)
        own=code[...,self.direct,:]
        cross=code.masked_fill(self.direct[...,None],0)
        max_cross=cross.masked_fill(self.direct[...,None],-torch.inf).amax(-2)
        features=torch.cat([own,cross.sum(-2)/7,max_cross,mean[...,None]/5,rates.std(2)[...,None]/3],axis=-1)
        return mean+1.5*torch.tanh(self.receiver(features).squeeze(-1)), adjusted.mean(2)


def fit(stride,steps,seeds):
    bank=OUT/f'train-s{stride}'
    if not (bank/'summary.json').exists():
        raise ValueError('Expected completed training bank')
    parts=[]
    for path in sorted(bank.glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:parts.append([z[k] for k in ('features','draws','powers','rates','weights')])
    feat,samples,power,rate,weights=[torch.from_numpy(np.concatenate(a)) for a in zip(*parts)]
    del parts
    torch.set_num_threads(2)
    for seed in seeds:
        started=perf_counter()
        torch.manual_seed(seed)
        model=CalibratedRate(feat.shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
        rng=np.random.default_rng(27284+seed)
        batch_size=8
        order=np.concatenate([rng.permutation(len(rate)) for _ in range(1+steps*batch_size//len(rate))])
        curve=[]
        for step in range(steps):
            i=order[step*batch_size:(step+1)*batch_size]
            receiver,link=model(feat[i],samples[i])
            diff=((receiver-rate[i])*weights[i,None]).sum(-1)
            ranking=F.smooth_l1_loss(diff-diff.mean(-1,keepdim=True),torch.zeros_like(diff))
            loss=F.smooth_l1_loss(receiver,rate[i])+.5*ranking+.1*F.smooth_l1_loss(link,power[i].float())
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if (step+1)%64==0:curve.append([step+1,float(loss.detach()),float(ranking.detach())])
        out=OUT/f's{stride}-t{steps}'/f'seed-{seed}'
        out.mkdir(parents=True,exist_ok=True)
        torch.save(dict(parameters=model.state_dict(),channels=feat.shape[-1]),out/'model.pt')
        write_json(out/'fit.json',dict(seed=seed,train_frames=len(rate),steps=steps,draws=steps*batch_size,
                   unique_frames=len(np.unique(order[:steps*batch_size])),seconds=perf_counter()-started,curve=curve))
        print('fit',seed,flush=True)


def evaluate(seed,stride,steps):
    started=perf_counter()
    torch.set_num_threads(2)
    out=OUT/f's{stride}-t{steps}'/f'seed-{seed}'
    state=torch.load(out/'model.pt',weights_only=True,map_location='cpu')
    model=CalibratedRate(state['channels']).eval()
    model.load_state_dict(state['parameters'])
    src=PROPOSALS/f'seed-{seed}'
    with np.load(src/'candidate-beams.npz',allow_pickle=False) as z:beams,keys=z['beam'],z['ids']
    with np.load(src/'dev-candidates.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(keys,z['ids'])
        prior=z['causal_scores'][...,list(z['score_order']).index('combined')]
    joint=JointDirections(seed)
    dev=load_routes('dev')
    pred=[];offset=0
    for r in dev:
        for fs in np.array_split(r.frames,8):
            part=slice(offset,offset+len(fs));offset=part.stop
            np.testing.assert_array_equal(keys[part],[(r.map_id,r.route_id,int(f)) for f in fs])
            x=batch(r,24,fs)
            weights=np.tile(r.weights,(len(x),1))
            scale=np.sqrt(TX_POWER/r.noise_w)
            mean,err=joint.posterior(x)
            feat,samples=packed_inputs(x*scale,mean*scale,err*scale,weights,beams[part])
            with torch.inference_mode():
                rates,_=model(torch.from_numpy(feat),torch.from_numpy(samples))
                pred.append((rates.numpy()*weights[:,None]).sum(-1))
    assert offset==len(keys)==624
    prediction=np.concatenate(pred)
    result={}
    for fraction in (0.,.25,.5,.75,1.):
        index=((1-fraction)*prior+fraction*prediction).argmax(1)
        beam=beams[np.arange(len(keys)),index]
        value=[];offset=0
        for r in dev:
            end=offset+len(r.frames)
            value.extend(score_physical(r.h[r.frames],beam[offset:end],r.weights,r.noise_w)[1])
            offset=end
        scores=aggregate(*keys[:,:2].T,np.asarray(value))
        result[str(fraction)]=scores
        save_npz(out/f'dev-{fraction:g}.npz',map_id=keys[:,0],route=keys[:,1],frame=keys[:,2],beam=beam,wsr=value)
    write_json(out/'dev.json',dict(frames=624,seed=seed,rows=result,elapsed=perf_counter()-started,
               ranker_sha256=file_digest(out/'model.pt'),candidate_sha256=file_digest(src/'candidate-beams.npz'),
               paired={f:paired_maps([r['map_wsr']],result['0.0']['map_wsr']) for f,r in result.items()}))
    print(seed,{k:round(v['mean_wsr_bit_s_hz'],5) for k,v in result.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','fit','dev'))
    parser.add_argument('--stride',type=int,default=8)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    args=parser.parse_args()
    if args.action=='prepare':training_bank(args.stride)
    elif args.action=='fit':fit(args.stride,args.steps,args.seeds)
    else:
        for seed in args.seeds:evaluate(seed,args.stride,args.steps)
