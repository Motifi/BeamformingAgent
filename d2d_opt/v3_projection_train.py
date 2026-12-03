"""Learn conditional beam-projected link power and its implication for receiver rates."""
import argparse
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_history.baseline import write_json
from .v3_projection_data import OUT


class ProjectedRate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.links=nn.Sequential(nn.Linear(channels+1,40),nn.SiLU(),nn.Linear(40,24),nn.SiLU())
        self.dist=nn.Linear(24,3)
        self.readout=nn.Sequential(nn.Linear(24*3+3,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.dist.weight)
        nn.init.zeros_(self.dist.bias)
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        uniform=torch.quasirandom.SobolEngine(8,scramble=True,seed=202601).draw(16)
        normal=torch.erfinv((2*uniform-1).clamp(-.9999,.9999))*np.sqrt(2.)
        self.register_buffer('draws',normal)
        self.register_buffer('direct',torch.eye(8,dtype=torch.bool))

    def forward(self, features, base):
        flags=self.direct.expand_as(base)
        inputs=torch.cat((features.float()/4,flags[...,None].float()),axis=-1)
        hidden=self.links(inputs)
        offset,left,right=self.dist(hidden).unbind(-1)
        median=(base+offset).clamp(0,24)
        left=F.softplus(left).clamp(max=5)
        right=F.softplus(right).clamp(max=5)
        normal=self.draws[:,None,:]
        log_power=(median.unsqueeze(-3)+normal*torch.where(normal<0,left.unsqueeze(-3),right.unsqueeze(-3))).clamp(0,25)
        power=torch.expm1(log_power)
        interference=power.masked_fill(self.direct,0).sum(-1)
        signal=torch.diagonal(power,dim1=-2,dim2=-1)
        rates=torch.log1p(signal/(1+interference))/np.log(2.)
        expected=rates.mean(-2)
        own=hidden[...,self.direct,:]
        cross=hidden.masked_fill(self.direct[...,None],0)
        strongest=cross.masked_fill(self.direct[...,None],-torch.inf).amax(-2)
        info=torch.cat([own,cross.sum(-2)/7,strongest,expected[...,None]/5,
                        rates.std(-2)[...,None]/3,torch.diagonal(median,dim1=-2,dim2=-1)[...,None]/4],axis=-1)
        prediction=expected+self.readout(info).squeeze(-1)
        quantiles=torch.stack([(median-1.28155*left).clamp_min(0),median,median+1.28155*right],axis=-1)
        return prediction,quantiles


def load_bank(folder):
    tensors=[]
    for path in sorted(folder.glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            tensors.append(tuple(z[k] for k in ('features','base','power','rates','weights')))
    return [torch.from_numpy(np.concatenate(array)) for array in zip(*tensors)]


def fit(seed, data, steps, batch_size, stride):
    started=perf_counter()
    features,base,power,rates,weights=data
    torch.manual_seed(seed)
    model=ProjectedRate(features.shape[-1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    rng=np.random.default_rng(seed+17404)
    schedule=np.concatenate([rng.permutation(len(rates)) for _ in range(1+steps*batch_size//len(rates))])
    loss_curve=[]
    for step in range(steps):
        idx=schedule[step*batch_size:(step+1)*batch_size]
        pred,quantiles=model(features[idx],base[idx])
        error=power[idx].float()[...,None]-quantiles
        tau=error.new_tensor([.1,.5,.9])
        calibration=torch.maximum(tau*error,(tau-1)*error).mean()
        total=(pred*weights[idx,None]).sum(-1)
        goal=(rates[idx]*weights[idx,None]).sum(-1)
        center=lambda values:values-values.mean(-1,keepdim=True)
        ranking=F.smooth_l1_loss(center(total),center(goal))
        accuracy=F.smooth_l1_loss(pred,rates[idx])
        loss=accuracy+.4*ranking+.12*calibration
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        if (step+1)%64==0:
            loss_curve.append([step+1,float(loss.detach()),float(calibration.detach()),float(ranking.detach())])
    folder=OUT/f's{stride}-t{steps}'/f'seed-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(channels=features.shape[-1],weights=model.state_dict()),folder/'ranker.pt')
    write_json(folder/'train.json',dict(seed=seed,steps=steps,batch=batch_size,bytes_features=features.nbytes,
               parameters=sum(p.numel() for p in model.parameters()),total_frames=len(features),
               unique_frames=int(len(np.unique(schedule[:steps*batch_size]))),seconds=perf_counter()-started,
               curve=loss_curve,candidate_count=features.shape[1]))
    print(seed,'trained',len(features),'frames',round(perf_counter()-started,2),'s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stride',type=int,default=8)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    folder=OUT/f'train-s{args.stride}'
    if not (folder/'summary.json').is_file():
        raise SystemExit('Training feature bank is incomplete')
    data=load_bank(folder)
    for seed in args.seeds:
        fit(seed,data,args.steps,args.batch,args.stride)
