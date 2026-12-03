"""Run a matched K24 correction from one final LFM state and registered system quantities."""
import argparse
import json
import math
import sys
import numpy as np
import torch
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,batch,save_npz,write_json
from d2d_history.data import history,load_routes
from .learned_replay import load_run
from .v3_beam_cache import SOURCE,OUT
from .v3_beam_joint_bank import source
from .v3_beam_joint_solver import JointForty
from .v3_beam_joint_model import PosteriorStep
from .v3_beam_joint_calibrated import CalibratedStep
from .v3_beam_joint_train import apply,prior_rates
from .v3_direction_api import JointDirections


class MatchedPolicy:
    def __init__(self,seed,folder):
        self.model,_,_,_,_=load_run(SOURCE/f"seed-{seed}")
        self.mod=sys.modules[self.model.__class__.__module__]
        self.posterior=JointDirections(0)
        self.solver=JointForty()
        self.net=(CalibratedStep() if "calibrated" in folder else PosteriorStep()).cuda().eval()
        self.net.load_state_dict(torch.load(OUT/folder/f"seed-{seed}/head.pt",weights_only=True,map_location="cpu"))

    @torch.no_grad()
    def decode(self,obs,wt,noise):
        if obs.ndim!=5 or obs.shape[1:]!=(24,8,8,4) or not np.iscomplexobj(obs):raise ValueError("Invalid complex CSI window")
        h=torch.tensor(obs.astype(np.complex64),device="cuda");w=torch.tensor(wt,device="cuda",dtype=torch.float32)
        n=torch.full((len(h),),noise,device="cuda",dtype=torch.float32)
        z=self.model.encode(h,w,n);ctx=z[:,1::2].reshape(len(h),8,8,-1)
        f=self.mod.decode(z,self.model.head.final_norm,self.model.head.features)
        rows=torch.view_as_complex(f[...,:-4].reshape(len(h),8,8,-1,4,2).contiguous())
        rows=rows*torch.expm1(8*f[...,-4:-3]).unsqueeze(-2)
        return dict(ctx=ctx.half(),weight=f[...,-3].mean(2)*4,rows=rows[...,20:,:]),rows[...,:24,:].permute(0,3,1,2,4).cpu().numpy()

    @torch.no_grad()
    def make_anchor(self,d,x,noise):
        m,e=self.posterior.posterior(x,noise_w=noise,normalized=True)
        m*=math.sqrt(TX_POWER/noise);e*=math.sqrt(TX_POWER/noise)
        w=d["weight"].double()
        mu=torch.from_numpy(m).cuda();err=torch.from_numpy(e).cuda()
        a,_,_=self.solver(mu,err,w)
        centered=e-e.mean(1,keepdims=True)
        cov=np.einsum("bsrti,bsrtj->brtij",centered.conj(),centered,optimize=True)/64
        return dict(anchor=a.to(torch.complex64),mu=mu.to(torch.complex64),cov=torch.tensor(cov,dtype=torch.complex64,device="cuda"),
                    innov=err[:,1::4].to(torch.complex64))

    @torch.no_grad()
    def choose(self,hidden,physics):
        d={**hidden,**physics}
        w,p,_,_=apply(self.net,d,slice(None))
        e=prior_rates(d,slice(None),w);e=e-e[:,:1]
        j=(.5*(e+p)*d["weight"][:,None]).sum(-1).argmax(-1)
        return w[torch.arange(len(w),device="cuda"),j].cpu().numpy()*math.sqrt(TX_POWER)

    def __call__(self,obs,weights,noise):
        d,x=self.decode(obs,weights,noise)
        return self.choose(d,self.make_anchor(d,x,noise))


def replay(seed,folder):
    policy=MatchedPolicy(seed,folder)
    x,ids,ref_w,noise=source(0,"dev")
    root=OUT/"joint40/seed-0/dev"
    inputs={k:torch.from_numpy(np.load(root/(k+".npy"))).cuda() for k in ("mu","cov","innov","anchor")}
    torch.set_num_threads(1);off=0;hits=0;rows=[];scores=[];checks=[]
    for r in load_routes("dev"):
        for fs in np.array_split(r.frames,5):
            sl=slice(off,off+len(fs));off=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,int(f)) for f in fs])
            obs=batch(r,24,fs);wt=np.tile(r.weights,(len(fs),1))
            state,actual=policy.decode(obs,wt,r.noise_w)
            equal=(np.array_equal(actual,x[sl]) and np.array_equal(state["weight"].cpu().numpy(),ref_w[sl])
                   and np.all(noise[sl]==r.noise_w))
            if equal and not (sl.start==0 or sl.stop==len(ids)):
                hits+=len(obs);system={k:v[sl] for k,v in inputs.items()}
            else:
                system=policy.make_anchor(state,actual,r.noise_w)
                if equal:
                    native=policy.choose(state,system);cached=policy.choose(state,{k:v[sl] for k,v in inputs.items()})
                    checks.append(float(abs(native-cached).max()))
            pred=policy.choose(state,system)
            rows.append(pred);scores.extend(score_physical(r.h[fs],pred,r.weights,r.noise_w)[1])
    first=load_routes("dev")[0];f=int(first.frames[0]);obs=history(first.h,f,24)[None];wt=first.weights[None]
    p=policy(obs,wt,first.noise_w)
    changed=first.h.copy();changed[f:]*=(-3+11j)
    after=policy(history(changed,f,24)[None],wt,first.noise_w)
    np.testing.assert_array_equal(p,after)
    strong=np.concatenate(rows);scores=np.asarray(scores)
    dest=OUT/folder/f"seed-{seed}"
    save_npz(dest/"raw-matched.npz",ids=ids,beam=strong,wsr=scores)
    result=aggregate(ids[:,0],ids[:,1],scores)
    write_json(dest/"raw-matched.json",dict(score=result,frames=off,identical_decodes_reusing_anchor=hits,
               direct_online_checks=[float(q) for q in checks],batch1_future_perturbation_exact=bool(np.array_equal(p,after)),
               max_tx_power_error_w=float(abs((abs(strong)**2).sum(-1)-TX_POWER).max()),
               meaning="Single complete final hidden state per window. Cached strong anchors reused only after equality of their whole 24-frame decoded history and weights. First and last chunks run the solver live."))
    print(folder,seed,result["mean_wsr_bit_s_hz"],hits,checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",required=True);p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]);a=p.parse_args()
    for s in a.seeds:replay(s,a.folder)
