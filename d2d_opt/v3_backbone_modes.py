"""Train fresh numerical tokens and a mode-direction readout on the complete pretrained 230M model."""
import argparse
import json
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_beamforming.metrics import TX_POWER
from d2d_history.baseline import batch,write_json,save_npz,aggregate
from d2d_history.data import load_routes
from d2d_inkling.small_backbone import SmallBackbone
from d2d_inkling.schema import ModelConfig
from .v3_mode_network import OUT as FEATURE_ROOT,components


OUT=FEATURE_ROOT.parent/'backbone-modes'
N=24*8+4


class ModeBackbone(nn.Module):
    def __init__(self,features,context):
        super().__init__()
        self.context=context
        self.backbone=SmallBackbone.load('lfm2-230m')
        width=self.backbone.hidden
        self.token=nn.Sequential(nn.Linear(features*4+N,256),nn.GELU(),nn.Linear(256,width))
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),nn.Linear(128,8))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('place',torch.tensor([4096,256,16,1]),persistent=False)
        if context=='lora':self.backbone.attach_lora(ModelConfig(lora_layers=self.backbone.lora_layers))

    def forward(self,features,raw):
        amp=torch.linalg.vector_norm(raw,dim=-1).amax(1).clamp_min(1e-22)
        normal=raw.permute(0,2,3,1,4)/amp[...,None,None]
        scale=torch.log1p(amp)[...,None]/8
        # The first block carries the complete complex input and its physical scale.
        # The last 3 coordinates are system-independent port/role indices in [0,1].
        ids=torch.arange(8,device=raw.device,dtype=torch.float32)/7
        r=ids[None,:,None,None].expand(len(raw),8,8,1)
        t=ids[None,None,:,None].expand_as(r)
        numeric=torch.cat([torch.view_as_real(normal).flatten(-3),scale,r,t,(r==t).float()],axis=-1)
        integer=torch.round((numeric+2)*8192).clamp(0,65535).long()
        digits=(integer[...,None]//self.place)%16-8
        codes=torch.cat([digits.flatten(-2).float(),torch.full_like(scale,8)],axis=-1)
        codes=F.pad(codes,(0,self.backbone.hidden-codes.shape[-1])).flatten(1,2)*256
        query=self.token(torch.cat([features.float().flatten(-2)/4,numeric],axis=-1)).flatten(1,2)*.1
        tokens=torch.cat([codes,query],axis=1)
        if self.context=='identity':
            hidden=F.normalize(tokens,dim=-1)*self.backbone.hidden**.5*self.backbone.model.embedding_norm.weight
        else:hidden=self.backbone(tokens)
        out=5*torch.tanh(self.head(hidden[:,64:].float()).reshape(-1,8,8,4,2)/5)
        return out,hidden[:,:64].detach()

    def decoded(self,hidden):
        norm=self.backbone.model.embedding_norm.weight[:N*4+1]
        v=hidden[...,:N*4+1].float()/norm
        digit=(8*v[...,:-1]/v[...,-1:].clamp_min(1e-9)).reshape(len(v),8,8,N,4)
        numeric=((digit+8).round().clamp(0,15)*self.place).sum(-1)/8192-2
        raw=torch.view_as_complex(numeric[...,:192].reshape(-1,8,8,24,4,2).contiguous())
        return (raw*torch.expm1(8*numeric[...,192,None,None]).clamp_min(0)).permute(0,3,1,2,4)


def training_bank(stride):
    folder=FEATURE_ROOT/f'train-s{stride}'
    chunks=[]
    for route in load_routes('train'):
        with np.load(folder/f'{route.map_id}-{route.route_id}.npz') as z:
            x,y,active,frames=[z[k] for k in ('x','y','active','frame')]
        h=batch(route,24,frames)*np.sqrt(TX_POWER/route.noise_w)
        chunks.append((x,y,active,h.astype(np.complex64)))
    return [torch.from_numpy(np.concatenate(a)) for a in zip(*chunks)]


def train(data,seed,context,steps,stride):
    started=perf_counter();torch.manual_seed(seed)
    feats,y,active,raw=data
    model=ModeBackbone(feats.shape[-1],context).cuda()
    params=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=3e-4,weight_decay=.003)
    rng=np.random.default_rng(4416+seed);n=8
    order=np.concatenate([rng.permutation(len(y)) for _ in range(1+steps*n//len(y))])
    curve=[]
    for step in range(steps):
        idx=order[step*n:(step+1)*n]
        out,_=model(feats[idx].cuda(),raw[idx].cuda())
        valid=active[idx].cuda()
        loss=F.smooth_l1_loss(out[valid],y[idx].float().cuda()[valid],beta=.3)
        optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);optim.step()
        if (step+1)%128==0:curve.append([step+1,float(loss.detach())])
    torch.cuda.synchronize()
    folder=OUT/f'{context}-s{stride}-t{steps}'/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
    ck=dict(features=feats.shape[-1],token=model.token.state_dict(),head=model.head.state_dict(),
            revision=model.backbone.revision,adapters=model.backbone.adapter_state_dict() if context=='lora' else {})
    torch.save(ck,folder/'model.pt')
    write_json(folder/'train.json',dict(seed=seed,context=context,steps=steps,batch=n,frames=len(y),
               unique_frames=len(np.unique(order[:steps*n])),seconds=perf_counter()-started,
               parameters=sum(p.numel() for p in params),curve=curve,revision=model.backbone.revision))
    print('backbone',context,seed,'trained',flush=True)
    return model,folder


@torch.inference_mode()
def export(model,folder):
    dev=load_routes('dev');rows=[];ids=[];largest=0.
    for r in dev:
        for fs in np.array_split(r.frames,5):
            x=batch(r,24,fs)*np.sqrt(TX_POWER/r.noise_w)
            features=components(x)[0]
            hidden_output,carrier=model(torch.from_numpy(features).cuda(),torch.tensor(x,dtype=torch.complex64,device='cuda'))
            decoded=model.decoded(carrier).cpu().numpy()
            # Every physical reconstruction quantity is derived from the returned hidden state.
            _,base,basis,scale,active=components(decoded)
            y=hidden_output.cpu().numpy()
            delta=(y[...,0]+1j*y[...,1])*scale*active
            estimated=base+(delta[...,None,:]@basis.conj().swapaxes(-1,-2))[...,0,:]
            size=np.linalg.norm(estimated,axis=-1,keepdims=True)
            point=estimated*np.linalg.norm(base,axis=-1,keepdims=True)/np.maximum(size,1e-28)
            rows.append(point);ids.extend((r.map_id,r.route_id,int(f)) for f in fs)
            largest=max(largest,float(np.linalg.norm(decoded-x)/np.linalg.norm(x)))
    save_npz(folder/'dev-point.npz',ids=np.array(ids),point=np.concatenate(rows))
    write_json(folder/'export.json',dict(frames=len(ids),max_batch_relative_input_error=largest,
               input='Full time ordered complex normalized CSI through the final hidden values of 64 numerical and 64 query tokens.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stride',type=int,default=4)
    p.add_argument('--steps',type=int,default=512);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--contexts',nargs='+',choices=('identity','frozen','lora'),default=['frozen','lora','identity'])
    a=p.parse_args();torch.set_num_threads(2);data=training_bank(a.stride)
    for seed in a.seeds:
        for context in a.contexts:
            model,folder=train(data,seed,context,a.steps,a.stride)
            export(model.eval(),folder)
            del model
            torch.cuda.empty_cache()
