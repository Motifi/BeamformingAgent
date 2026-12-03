"""Improve an existing causal beam under the learned rate objective on the power sphere."""
import argparse
import json
import numpy as np
import torch
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.baseline_solver import draws
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from d2d_beamforming.metrics import TX_POWER,score_physical
from .predict_doppler import predict
from .rate_rank import Ranker,PARAMS,ROOT,OUT as RANK

def projected(h,w):
    return torch.einsum('brti,bkti->bkrt',h,w).abs().square()
def rates(p):
    signal=p.diagonal(dim1=-2,dim2=-1)
    eye=torch.eye(8,dtype=torch.bool)
    return torch.log1p(signal/(1+p.masked_fill(eye,0).sum(-1)))/np.log(2)
def fields(p):
    cross=p.masked_fill(torch.eye(8,dtype=torch.bool),0)
    top=cross.topk(3,dim=-1).values
    return torch.stack([torch.log1p(t) for t in (p.diagonal(dim1=-2,dim2=-1),cross.sum(-1),top[...,0],top[...,1],top[...,2])]+[rates(p)],dim=-1)

class Objective:
    def __init__(self,x,mu,cov,wt,model,alpha):
        last=x[:,-8:]
        hs=[mu,predict(last,('fb',5,.0001)),predict(last[:,-4:],('fb',3,1e-7)),last[:,-1],last[:,-2],last[:,-4],
            predict(last[:,:-1],PARAMS)]
        self.rows=[torch.tensor(h,dtype=torch.complex128) for h in hs]
        self.cov=torch.tensor(cov,dtype=torch.complex128)
        self.samples=torch.tensor(draws(mu,cov,32),dtype=torch.complex128)
        self.weight=torch.tensor(wt,dtype=torch.float64)
        self.net=model;self.alpha=alpha
    def value(self,w):
        allp=[projected(h,w) for h in self.rows]
        ps=[fields(p) for p in allp]
        cross=torch.einsum('bkti,brtij,bktj->bkrt',w.conj(),self.cov,w).real.clamp_min(0)
        powers=torch.einsum('bsrtp,bktp->bskrt',self.samples,w).abs().square()
        rr=rates(powers);expected=rr.mean(1)
        inputs=torch.cat([*ps[:6],fields(cross),fields(allp[0]+cross),ps[6]-ps[3],torch.stack([expected,
            rr.std(1,correction=0),torch.quantile(rr,.1,dim=1),torch.quantile(rr,.9,dim=1)],dim=-1)],dim=-1)
        learned=self.net(inputs.float(),expected.float()).double()
        return (((1-self.alpha)*expected+self.alpha*learned)*self.weight[:,None]).sum(-1)
    def direction(self,w):
        with torch.enable_grad():
            v=w.detach().requires_grad_()
            score=self.value(v[:,None])
            grad,=torch.autograd.grad(score.sum(),v)
        mu=self.rows[0];q=mu.conj().unsqueeze(-1)*mu.unsqueeze(-2)+self.cov
        p=torch.einsum('bti,brtij,btj->brt',w.conj(),q,w).real.clamp_min(0)
        signal=p.diagonal(dim1=-2,dim2=-1)
        den=1+p.masked_fill(torch.eye(8,dtype=torch.bool),0).sum(-1)
        price=self.weight*signal/(den*(den+signal))
        metric=torch.eye(4)+torch.einsum('br,brtij->btij',price.to(q.dtype),q)
        # Remove radial and arbitrary complex-phase motion in the local quadratic metric.
        pair=torch.linalg.solve(metric,torch.stack([grad,w],dim=-1))
        a,b=pair[...,0],pair[...,1]
        multiplier=(w.conj()*a).sum(-1,keepdim=True)/(w.conj()*b).sum(-1,keepdim=True).real.clamp_min(1e-12)
        v=a-b*multiplier
        return v*(.12/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
    def run(self,w,marks):
        unit=lambda v:v/torch.linalg.vector_norm(v,dim=-1,keepdim=True)
        for i in range(max(marks)+1):
            if i in marks: yield i,w.numpy()*np.sqrt(TX_POWER)
            if i==max(marks): break
            with torch.no_grad():
                direction=self.direction(w)
                steps=(0.,.03125,.125,.5,1.,2.)
                arm=torch.stack([unit(w+s*direction) for s in steps],dim=1)
                val=self.value(arm)
                w=arm[torch.arange(len(w)),val.argmax(1)].detach()
def run(seed,alpha,steps):
    out=ROOT/'results/optimization-v2/rank-transfer'/f'seed-{seed}'
    with np.load(out/'hidden-decoded.npz') as p:
        x,mu,cov,wt,ids=[p[key] for key in ('history_norm','mean_norm','cov_norm','weights','ids')]
    with np.load(out/'n32-s12-multiple/ranked.npz') as z:
        w=z['beam'];ref=z['wsr']
        np.testing.assert_array_equal(np.stack([z[s] for s in ('map_id','route','frame')],axis=-1),ids)
    model=Ranker(58).eval();model.load_state_dict(torch.load(RANK/f's512-stride4/seed-{seed}/ranker.pt',weights_only=True,map_location='cpu'))
    ts={s:[] for s in steps}
    pos=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,5):
            sl=slice(pos,pos+len(fs));pos=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            obj=Objective(x[sl],mu[sl].astype(complex),cov[sl].astype(complex),wt[sl],model,alpha)
            init=torch.tensor(w[sl]/np.sqrt(TX_POWER),dtype=torch.complex128)
            for step,beam in obj.run(init,steps):
                score=score_physical(r.h[fs],beam,r.weights,r.noise_w)[1]
                ts[step].append((beam,score))
    report={};out=out/f'gradient-a{alpha:g}';out.mkdir(exist_ok=True)
    baseline=aggregate(*ids[:,:2].T,ref)
    for s,parts in ts.items():
        beam,score=[np.concatenate(a) for a in zip(*parts)]
        keep=aggregate(*ids[:,:2].T,score)
        report[s]=paired_maps([keep['map_wsr']],baseline['map_wsr'])
        save_npz(out/f'beams-{s}.npz',map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],wsr=score,beam=beam)
    write_json(out/'summary.json',dict(k=8,seed=seed,alpha=alpha,compared=report))
    print(seed,alpha,[(s,v['model']) for s,v in report.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--alpha',nargs='+',type=float,default=[.5,1.])
    p.add_argument('--steps',type=int,nargs='+',default=[0,1,3,8]);a=p.parse_args()
    torch.set_num_threads(2)
    for alpha in a.alpha: run(a.seed,alpha,sorted(set(a.steps)))
