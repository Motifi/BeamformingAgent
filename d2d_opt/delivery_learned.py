"""Batch-one delivery of a specific frozen learned checkpoint and its registered solver."""
import argparse
import json
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import history,load_routes,PROTOCOL_ID
from .delivery import OUT
from .delivery_solver import FourPort,KERNEL
from .delivery_multiscale import grouped_forward
from .learned_replay import load_run


class AsyncLinalg:
    @staticmethod
    def solve(a,b):
        return torch.linalg.solve_ex(a,b,check_errors=False).result

    def __getattr__(self,key):
        return getattr(torch.linalg,key)


class GraphTorch:
    """The replay module's tensor literals are fixed, resident inference constants."""
    def __init__(self):
        self.linalg=AsyncLinalg()
        self.cache={}

    def tensor(self,values,**kwargs):
        key=(tuple(values),tuple(sorted(kwargs.items())))
        if key not in self.cache:
            self.cache[key]=torch.tensor(values,**kwargs)
        return self.cache[key]

    def __getattr__(self,key):
        return getattr(torch,key)


def inputs(obs,w,n):
    return torch.from_numpy(obs.copy())[None],torch.tensor(w,dtype=torch.float32)[None],torch.tensor([n])


class LearnedGraph:
    @torch.inference_mode()
    def __init__(self,model,example,steps,group_ar=False):
        self.algebra=FourPort()
        src=KERNEL.read_text()+KERNEL.with_name('delivery_learned_shift.cu').read_text()
        self.shift=torch.cuda._compile_kernel(src,'learned_shift4')
        if getattr(model.head,'implicit',False):
            self.implicit_kernel=torch.cuda._compile_kernel(src,'implicit_sphere4')
        self.mod=sys.modules[model.__class__.__module__]
        subs=[s for k in (2,3,4,5) for s in combinations(range(8),k)]
        self.mask=torch.tensor([[i in s for i in range(8)] for s in subs],device='cuda')
        self.cross=(1.-torch.eye(8,device='cuda'))[None,:,:,None,None]
        self.ix=torch.arange(8,device='cuda')
        self.eye=torch.eye(4,device='cuda')
        self.x=tuple(t.cuda() for t in example)
        self.host=tuple(torch.empty_like(t,pin_memory=True) for t in example)
        self.beam=torch.empty((8,4),dtype=torch.complex64,pin_memory=True)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.graph=torch.cuda.CUDAGraph()
        self.api=GraphTorch()
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.mod,'torch',self.api))
            for stem in ('learned_forecast','learned_projection'):
                component=sys.modules.get(f'{self.mod.__package__}.{stem}')
                if component:
                    stack.enter_context(patch.object(component,'torch',self.api))
                forecast=getattr(model,'forecast',None)
                if stem=='learned_forecast' and component and forecast and forecast.k in (16,24):
                    if group_ar:
                        def grouped(x,ar,source=component):
                            return grouped_forward(x,ar,source)
                        stack.enter_context(patch.object(forecast,'forward',grouped))
                        continue
                    # Main and backtest multiscale predictions share identical intervals.
                    # Keep only tensors belonging to this particular forward/capture.
                    compute=component.bounded_fit
                    memo={}
                    def unique_fit(x,order,ridge,ar,fb=True):
                        key=(x.untyped_storage().data_ptr(),x.storage_offset(),tuple(x.shape),
                             tuple(x.stride()),order,ridge,fb)
                        if key not in memo:
                            memo[key]=compute(x,order,ridge,ar,fb)
                        return memo[key]
                    hook=forecast.register_forward_pre_hook(lambda *_: memo.clear())
                    stack.callback(hook.remove)
                    stack.callback(memo.clear)
                    stack.enter_context(patch.object(component,'bounded_fit',unique_fit))
            stack.enter_context(patch.object(self.mod,'protected_starts',self.protected))
            stack.enter_context(patch.object(self.mod,'sphere_update',self.sphere))
            if getattr(model.head,'implicit',False):
                stack.enter_context(patch.object(self.mod.Sphere,'apply',self.implicit_sphere))
            if getattr(model,'context','lfm')!='identity':
                # Native causal attention without padding matches the eager LFM2 model.
                def masks(_,xs,kwargs):
                    return xs,dict(kwargs,attention_mask={'conv':None,'full_attention':None})
                hook=model.backbone.model.register_forward_pre_hook(masks,with_kwargs=True)
                stack.callback(hook.remove)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(*self.x,steps)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph,stream=stream):
                self.output=model(*self.x,steps)[0][0]

    def protected(self,q,mu,weight,top,differentiate=False):
        a=torch.einsum('bsr,brtij->bstij',(weight[:,None]*self.mask).to(q.dtype),q*self.cross)
        eigen,vec=self.algebra.eig(a)
        direct=mu[:,None,self.ix,self.ix].conj()
        coef=vec.mH@direct.unsqueeze(-1)
        matched=self.mod.unit((vec@(coef/(1+eigen.clamp_min(0).unsqueeze(-1)))).squeeze(-1))
        null=torch.where(self.mask[None,:,:,None],matched,vec[...,0])
        candidates=torch.stack([matched,null],dim=2).flatten(1,2)
        index=self.mod.rate_terms(q,mu,candidates,weight)[0].topk(top,dim=1).indices
        return candidates[torch.arange(len(q),device=q.device)[:,None],index]

    def sphere(self,a,b):
        s,u=self.algebra.eig(a)
        b=b.contiguous()
        n=b.numel()//4
        ridge=torch.empty(a.shape[:-2],device=a.device,dtype=torch.float64)
        self.shift(grid=((n+31)//32,1,1),block=(32,1,1),args=[s,u,b,ridge,n])
        mat=a+ridge[...,None,None]*self.eye
        return self.mod.unit(AsyncLinalg.solve(mat,b.unsqueeze(-1)).squeeze(-1))

    def implicit_sphere(self,a,b):
        s,u=self.algebra.eig(a)
        b=b.contiguous()
        n=b.numel()//4
        out=torch.empty_like(b)
        self.implicit_kernel(grid=((n+31)//32,1,1),block=(32,1,1),args=[s,u,b,out,n])
        return out

    @torch.inference_mode()
    def __call__(self,obs,weight,noise):
        for src,host,gpu in zip(inputs(obs,weight,noise),self.host,self.x,strict=True):
            host.copy_(src)
            gpu.copy_(host,non_blocking=True)
        self.graph.replay()
        self.beam.copy_(self.output,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.beam.numpy().copy()


def run(args):
    torch.set_num_threads(2)
    folder=ROOT/'results/optimization-v2/learned'/args.name/f'seed-{args.seed}'
    model,_,train,cfg,metrics=load_run(folder)
    routes=load_routes('dev')
    k=cfg['history']
    steps=train.eval_refine
    t0=perf_counter()
    first=routes[0]
    if args.eager:
        @torch.inference_mode()
        def send(obs,w,n):
            inp=[t.cuda() for t in inputs(obs,w,n)]
            return model(*inp,steps)[0][0].cpu().numpy()
    else:
        ex=inputs(history(first.h,first.frames[0],k),first.weights,first.noise_w)
        send=LearnedGraph(model,ex,steps,args.group_ar)
    for f in first.frames[:24]:
        send(history(first.h,f,k),first.weights,first.noise_w)
    setup=perf_counter()-t0
    keys,ms,beams,score,held=[],[],[],[],[]
    for r in routes:
        first_beam=None
        for f in r.frames:
            start=perf_counter()
            w=send(history(r.h,f,k),r.weights,r.noise_w)
            ms.append(1000*(perf_counter()-start))
            beams.append(w)
            score.append(score_physical(r.h[f:f+1],w[None],r.weights,r.noise_w)[1][0])
            if first_beam is None:
                first_beam=w
            held.append(score_physical(r.h[f:f+1],first_beam[None],r.weights,r.noise_w)[1][0])
            keys.append((r.map_id,r.route_id,int(f)))
            if args.limit and len(ms)>=args.limit:
                break
        if args.limit and len(ms)>=args.limit:
            break
    keys=np.asarray(keys)
    summary=aggregate(keys[:,0],keys[:,1],np.asarray(score))
    name='eager' if args.eager else 'graph-grouped' if args.group_ar else 'graph'
    path=OUT/'learned'/args.name/('probe' if args.limit else 'full')/f'seed-{args.seed}'/name
    path.mkdir(parents=True,exist_ok=True)
    save_npz(path/'frames.npz',keys=keys,beam=beams,wsr=score,first_beam_wsr=held,latency_ms=ms)
    q=np.percentile(ms,[50,95,99])
    stale=aggregate(keys[:,0],keys[:,1],np.asarray(held))
    out=dict(protocol=PROTOCOL_ID,args=vars(args),checkpoint_sha256=metrics['checkpoint_sha256'],k=k,
        eval_refine=steps,calls=len(ms),setup_and_warmup_s=setup,gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),scope='host chronological complex CSI packing through host send-ready beam',
        p50_ms=q[0],p95_ms=q[1],p99_ms=q[2],by_12ms=int((np.asarray(ms)<=12).sum()),**summary,
        route_first_reused=stale,per_frame_minus_route_first=summary['mean_wsr_bit_s_hz']-stale['mean_wsr_bit_s_hz'],
        source_sha256=file_digest(Path(__file__)),shift_sha256=file_digest(KERNEL.with_name('delivery_learned_shift.cu')))
    with np.load(folder/'frames.npz') as reference:
        ref_keys=np.column_stack([reference[tag] for tag in ('map_id','route','send_frame')])
        np.testing.assert_array_equal(keys,ref_keys[:len(keys)])
        drift=np.asarray(score)-reference['wsr'][:len(keys)]
        out['archived_evaluation_batch']=train.eval_batch
        out['wsr_delta_vs_archived_mean']=float(drift.mean())
        out['wsr_abs_delta_vs_archived_mean']=float(np.abs(drift).mean())
        out['wsr_abs_delta_vs_archived_p99']=float(np.percentile(np.abs(drift),99))
        out['wsr_abs_delta_vs_archived_max']=float(np.abs(drift).max())
    write_json(path/'summary.json',out)
    print(args.name,args.seed,name,len(ms),summary['mean_wsr_bit_s_hz'],q,out['by_12ms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='hidden-fb-risk-t512')
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--eager',action='store_true')
    p.add_argument('--group-ar',action='store_true',help='batch equal-size multiscale AR fits from the same request')
    a=p.parse_args()
    seeds=a.seeds
    del a.seeds
    with torch.inference_mode(False):
        for seed in seeds:
            a.seed=seed
            run(a)
