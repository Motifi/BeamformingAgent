"""Fit conditional mixture components for gauge-aligned four-port errors that move strong nulls."""
import argparse
import math
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .learned import refine
from .v3_beam_joint_bank import source
from .v3_coordinate_field import evaluate_bank
from .v3_joint_calibration import OUT as CAL, CalibratedRate
from .v4_multibeam import norm,phase,complex_view,components
from .v4_multibeam_train import BASE,V3,OUT,curve_ids


def packet(h,point,innov,ctx,alt):
    period=phase((point[...,1:]*point[...,:-1].conj()).sum(-1,keepdim=True))
    p=torch.arange(4,device=h.device)
    system=(phase(point.gather(-1,point.abs().argmax(-1,keepdim=True)))*period.pow(p)).conj()
    mu=point*system
    def convert(x):
        return x*phase((x.conj()*point.unsqueeze(-2)).sum(-1,keepdim=True))*system.unsqueeze(-2)
    sc=(norm(innov).square().mean(1)+.000009*norm(mu).square()+1e-7).sqrt()
    hist=convert(h.permute(0,2,3,1,4))
    delta=(hist-mu.unsqueeze(-2))/sc.unsqueeze(-2)
    basis=(convert(alt)-mu.unsqueeze(-2))/sc.unsqueeze(-2)
    basis=basis*(5/norm(basis).clamp_min(5))
    cap=delta/(1+norm(delta)/6)
    cross=(~torch.eye(8,device=h.device,dtype=torch.bool)).expand(len(h),-1,-1)
    scal=torch.cat([torch.log1p(norm(mu))/4,torch.log1p(sc)/3,(sc/(norm(mu)+.0001)).clamp_max(5),
                     cross[...,None].float()],-1)
    f=torch.cat([components(cap.flatten(-2)),components(basis.flatten(-2)),components(mu/(norm(mu)+1e-5)),scal,ctx],-1)
    return f,basis,mu,sc,system


class ChannelMixture(nn.Module):
    def __init__(self,inputs=316,modes=4,width=80):
        super().__init__();self.k=modes
        self.link=nn.Sequential(nn.Linear(inputs,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,modes*(1+10+8+8+16)))
        nn.init.normal_(self.out[-1].weight,std=.007);nn.init.zeros_(self.out[-1].bias)

    def forward(self,f,basis):
        local=self.link(f)
        head=self.out(torch.cat([local,local.mean(1,keepdim=True).expand_as(local),local.mean(2,keepdim=True).expand_as(local)],-1))
        raw=head.unflatten(-1,(self.k,43))
        gain=raw[...,1:11].tanh()
        mean=(gain.unsqueeze(-1)*basis.unsqueeze(-3)).sum(-2)+.35*complex_view(raw[...,11:19].tanh())
        std=.018+F.softplus(raw[...,19:27]-1.5).clamp_max(4)
        factor=.9*raw[...,27:].unflatten(-1,(8,2)).tanh()
        return raw[...,0],components(mean),std,factor


def likelihood(out,target,importance):
    logits,mean,std,f=out
    z=(target.unsqueeze(-2)-mean)/std;v=f/std.unsqueeze(-1)
    mt=torch.eye(2,device=v.device)+v.mT@v
    l=torch.linalg.cholesky(mt);a=v.mT@z[...,None]
    q=(z.square().sum(-1)-(a*torch.cholesky_solve(a,l)).sum((-1,-2))).clamp_min(0)
    logdet=std.log().sum(-1)+l.diagonal(dim1=-1,dim2=-2).log().sum(-1)
    # A four-degree multivariate Student density limits undue influence of rare births/occlusion.
    score=logits.log_softmax(-1)-6*torch.log1p(q/4)-logdet
    return (-torch.logsumexp(score,-1)*importance).mean()/8


def design(draws,seed):
    u=torch.quasirandom.SobolEngine(64*11,scramble=True,seed=seed).draw(draws).cuda().view(draws,8,8,11).clamp_(1e-5,1-1e-5)
    return u[...,0],1.41421356237*torch.erfinv(2*u[...,1:]-1)


def generated(out,z,mode):
    logits,mu,std,f=out;u,g=z;b,r,t,k,d=mu.shape
    comp=(logits.softmax(-1).cumsum(-1)[:,None]<u[None,...,None]).sum(-1).clamp_max(k-1)
    row=torch.arange(b,device=g.device)[:,None,None,None]
    rr=torch.arange(r,device=g.device)[None,None,:,None];tt=torch.arange(t,device=g.device)[None,None,None,:]
    m=mu[row,rr,tt,comp];s=std[row,rr,tt,comp];fac=f[row,rr,tt,comp]
    center=(mu*logits.softmax(-1).unsqueeze(-1)).sum(-2)
    delta=m+s*g[None,...,:8]+(fac@g[None,...,8:,None]).squeeze(-1)-center[:,None]
    if mode=="random":
        delta=delta.norm(dim=-1,keepdim=True)*F.normalize(g[None,...,:8].roll(2,-1),dim=-1)
    return complex_view(center),complex_view(center[:,None]+delta)


@torch.no_grad()
def data(seed,kind):
    split="train" if kind=="train" else "dev"
    x,ids,w,noise=source(seed,split);folder=BASE/f"cache-{seed}"/split
    ctx=np.load(folder/"ctx.npy",mmap_mode="r");alts=np.load(folder/"rows.npy",mmap_mode="r")
    if kind in ("train","joint"):
        path=BASE/"joint40/seed-0"/split
        np.testing.assert_array_equal(ids,np.load(path/"ids.npy"))
        point,inn,anchor=[np.load(path/(k+".npy"),mmap_mode="r") for k in ("mu","innov","anchor")]
    else:
        with np.load(V3/f"doppler/scenario-control/seed-{seed}/posterior.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"]);world=z["samples"];point=world.mean(1);inn=world[:,1::4]-point[:,None]
        with np.load(V3/f"beam-blend/seed-{seed}/learned-polished.npz") as z:
            np.testing.assert_array_equal(ids,np.stack([z[k] for k in ("map_id","route","frame")],-1));anchor=z["beam"]/math.sqrt(TX_POWER)
    ys=np.load(folder/"truth.npy",mmap_mode="r") if split=="train" else None
    out={}
    for i in range(0,len(ids),64):
        sl=slice(i,i+64);to=lambda y,dt:torch.as_tensor(np.array(y[sl],copy=True),device="cuda",dtype=dt)
        h,p,e,a,alt=(to(y,torch.complex64) for y in (x,point,inn,anchor,alts))
        ct=to(ctx,torch.float16).float().unflatten(-1,(32,32)).mean(-1)
        f,basis,mu,sc,system=packet(h,p,e,ct,alt)
        add=dict(f=f.half(),basis=basis,mu=mu,sc=sc,system=system,anchor=a,weight=to(w,torch.float32),
                 original=p[:,None]+e)
        if ys is not None:
            truth=to(ys,torch.complex64);aligned=truth*phase((truth.conj()*p).sum(-1,keepdim=True))*system
            add["target"]=components((aligned-mu)/sc);add["true_power"]=(truth*a[:,None]).sum(-1).abs().square()
        for k,v in add.items():out.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in out.items()},ids


def fitting(d,seed,steps):
    torch.manual_seed(seed);net=ChannelMixture(d["f"].shape[-1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.004)
    vis=curve_ids(len(d["f"]),steps,32,seed+296);log=[];curve=[];start=perf_counter()
    for t,v in enumerate(vis,1):
        ix=torch.as_tensor(v,device="cuda");out=net(d["f"][ix].float(),d["basis"][ix])
        logits,means,_,_=out
        mu,sc,system=(d[k][ix] for k in ("mu","sc","system"));an=d["anchor"][ix]
        importance=(1+.18*torch.log1p(norm(mu).squeeze(-1))).clamp_max(3)
        den=likelihood(out,d["target"][ix],importance)
        physical=(mu.unsqueeze(-2)+sc.unsqueeze(-2)*complex_view(means))*system.conj().unsqueeze(-2)
        power=(physical*an[:,None,:,None]).sum(-1).abs().square()
        expected=(logits.softmax(-1)*torch.log1p(power)).sum(-1)
        leakage=F.smooth_l1_loss(expected,torch.log1p(d["true_power"][ix]),beta=.15,reduction="none")
        leakage=(leakage*importance).mean()
        loss=den+.8*leakage
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        if t==1:grad=[float(net.link[0].weight.grad.norm()),float(net.out[-1].weight.grad.norm())]
        opt.step();log.append([float(den.detach()),float(leakage.detach()),float(gn)])
        if t%128==0 or t==steps:
            curve.append([t,*np.mean(log,0).tolist()]);log=[]
    return net,dict(seconds=perf_counter()-start,visits=vis.size,distinct=len(np.unique(vis)),first_layer_output_grad=grad,curve=curve)


@torch.no_grad()
def field_beams(worlds,central,anchor,weight,mode,nsteps):
    # Same solver, number of proposal slots and interpolation schedule for every distribution.
    b,n=worlds.shape[:2];h=worlds.reshape(-1,8,8,4).to(torch.complex128)
    if mode=="single":h=central[:,None].expand(-1,n,-1,-1,-1).reshape(-1,8,8,4).to(torch.complex128)
    wt=weight[:,None].expand(-1,n,-1).reshape(-1,8).double()
    start=anchor[:,None].expand(-1,n,-1,-1).reshape(-1,8,4).to(h.dtype)
    q=h.conj().unsqueeze(-1)*h.unsqueeze(-2)
    cand=refine(q,h,wt,start[:,None],nsteps,True)[0][:,0]
    cand=cand*phase((cand.conj()*start).sum(-1,keepdim=True))
    alpha=torch.tensor([.25,.55,1.],device=h.device,dtype=torch.float64)
    if mode=="single":
        idx=torch.arange(n,device=h.device).repeat(b)
        alpha=(.75+(.5/n)*idx[:,None,None,None])*alpha[None,:,None,None]
    else:alpha=alpha[None,:,None,None]
    v=start[:,None]+alpha*(cand-start)[:,None]
    return torch.cat([anchor[:,None],(v/norm(v)).to(anchor.dtype).reshape(b,n*3,8,4)],1)


@torch.no_grad()
def score(w,h,wt):
    weight=wt[:,None,None];total=0.;den=0
    for i in range(0,h.shape[1],8):
        samples=h[:,i:i+8]
        field=torch.einsum("bsrtp,bktp->bksrt",samples,w)
        p=field.abs().square();sig=p.diagonal(dim1=-2,dim2=-1)
        it=1+p.masked_fill(torch.eye(8,dtype=torch.bool,device=p.device),0.).sum(-1)
        total+=(weight*torch.log2(1+sig/it)).sum((-1,-2));den+=len(samples[0])
    return total/den


@torch.no_grad()
def evaluate(net,d,ids,seed,kind,a,folder):
    draw=design(a.draws,seed+719);held=design(a.draws,seed+9791)
    saved={k:{} for k in ("population","random","single","original")}
    x,keys,_,_=source(seed,"dev");np.testing.assert_array_equal(ids,keys)
    calck=torch.load(CAL/f"s8-t512/seed-{seed}/model.pt",weights_only=True,map_location="cpu")
    cal=CalibratedRate(calck["channels"]).eval();cal.load_state_dict(calck["parameters"])
    pos=0
    for route in load_routes("dev"):
        for fs in np.array_split(route.frames,6):
            sl=slice(pos,pos+len(fs));pos=sl.stop
            np.testing.assert_array_equal(ids[sl],[(route.map_id,route.route_id,f) for f in fs])
            out=net(d["f"][sl].float(),d["basis"][sl]);mu=d["mu"][sl];sc=d["sc"][sl];g=d["system"][sl].conj()
            conv=lambda v:(mu[:,None]+sc[:,None]*v)*g[:,None]
            conditional=conv(generated(out,held,"population")[1])
            original=d["original"][sl];wt=d["weight"][sl];anchor=d["anchor"][sl]
            before={}
            for mode in saved:
                c,dr=generated(out,draw,mode);worlds=conv(dr);central=(mu+sc*c)*g
                if mode=="original":
                    indices=torch.arange(a.draws,device=mu.device)%original.shape[1]
                    scales=torch.linspace(.4,1.4,a.draws,device=mu.device)[None,:,None,None,None]
                    center=original.mean(1,keepdim=True);worlds=center+scales*(original[:,indices]-center)
                w=field_beams(worlds,central,anchor,wt,mode,a.solve_steps)
                orig=score(w,original,wt);learned=score(w,conditional,wt);blend=.5*(orig+learned)
                keep=torch.cat([torch.zeros((len(fs),1),dtype=torch.long,device=wt.device),blend.topk(min(16,blend.shape[1]),dim=1).indices],1)
                ix=torch.arange(len(fs),device=w.device)[:,None]
                h0=original.mean(1);e0=original-h0[:,None]
                subset=(w[ix,keep]*math.sqrt(TX_POWER)).cpu().numpy()
                field=evaluate_bank(cal,x[sl],h0.cpu().numpy(),e0.cpu().numpy(),wt.cpu().numpy(),subset)
                pick=keep[ix[:,0],(blend.gather(1,keep)+torch.as_tensor(field,device=w.device)).argmax(1)]
                before[mode]=(w.cpu().numpy()*math.sqrt(TX_POWER),{label:v.cpu().numpy() for label,v in {
                    "empirical":orig.argmax(1),"generated":learned.argmax(1),"mixed":blend.argmax(1),"calibrated":pick}.items()})
            for mode,(w,ch) in before.items():
                s=np.stack([score_physical(route.h[fs],w[:,j],route.weights,route.noise_w)[1] for j in range(w.shape[1])],1)
                result=dict(true_wsr=s,upper=s.max(1),anchor=s[:,0],oracle_beam=w[np.arange(len(w)),s.argmax(1)])
                for name,j in ch.items():
                    result[name]=s[np.arange(len(s)),j];result[name+"_beam"]=w[np.arange(len(w)),j];result[name+"_index"]=j
                for k,v in result.items():saved[mode].setdefault(k,[]).append(v)
    records={}
    for mode,rows in saved.items():
        out={k:np.concatenate(v) for k,v in rows.items()}
        save_npz(folder/f"{kind}-{mode}.npz",ids=ids,**out)
        stats={k:aggregate(ids[:,0],ids[:,1],out[k]) for k in ("upper","anchor","empirical","generated","mixed","calibrated")}
        records[mode]=stats
    write_json(folder/f"{kind}-summary.json",records)
    print("CHANNEL",seed,kind,{k:{n:round(z["mean_wsr_bit_s_hz"],5) for n,z in v.items()} for k,v in records.items()},flush=True)


def run(seed,a):
    folder=OUT/f"channel-t{a.steps}-s{a.draws}-w{a.solve_steps}"/f"seed-{seed}";folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);start=perf_counter();d,ids=data(seed,"train");net,cost=fitting(d,seed,a.steps)
    torch.save(net.state_dict(),folder/"distribution.pt");del d
    write_json(folder/"training.json",dict(seed=seed,train_frames=len(ids),cost=cost,worlds=a.draws,steps=a.solve_steps,
        setup_and_fit_seconds=perf_counter()-start,model="4 component conditional complex row mixture, empirical projected power and Student density"))
    print("FIT",seed,cost["seconds"],flush=True)
    for kind in ("joint","champion"):
        dev,did=data(seed,kind);evaluate(net,dev,did,seed,kind,a,folder)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=1024);p.add_argument("--draws",type=int,default=32)
    p.add_argument("--solve-steps",type=int,default=6);a=p.parse_args();run(a.seed,a)
