"""K24 four-port tangent forecasts and training-route joint innovation candidates."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import batch, write_json
from d2d_history.baseline_predictor import link_features
from d2d_history.data import PROTOCOL_ID, load_routes
from .predict_doppler import fb_ar
from .predict_nonlinear import ri, tangent, unit_phase


OUT = ROOT / "results/optimization-v3/directions"
SCALES = ((4,3,1e-6),(6,3,1e-5),(8,4,1e-5),(12,6,3e-5),(16,8,1e-4),(24,12,1e-4))
EPS = 1e-35


def aligned(value, reference):
    return value * unit_phase((value.conj() * reference).sum(-1))[..., None]


def features(history):
    """Read chronological complex [batch,24,Rx,Tx,port], with no target argument."""
    x = np.asarray(history, np.complex128)
    if x.shape[1:] != (24,8,8,4):
        raise ValueError("Expected complete K24 CSI")
    grouping, ramp, power = link_features(x)
    scale = np.sqrt(np.maximum(power, EPS))
    forecast, residuals, risk = [], [], []
    for window, order, ridge in SCALES:
        current = fb_ar(x[:, -window:], order, ridge)
        forecast.append(current)
        past = []
        variance = []
        for age in (1, 2):
            prefix = x[:, max(0, 24-age-window):24-age]
            back = fb_ar(prefix, min(order, prefix.shape[1]-1), ridge)
            err = aligned(x[:, -age], back) - back
            past.append(err * unit_phase((back.conj()*current).sum(-1))[..., None])
            variance.append((abs(err)**2).sum(-1) /
                            np.maximum((abs(prefix)**2).sum(-1).max(1), EPS))
        residuals.append(past)
        risk.append((2*variance[0]+variance[1])/3)
    modes = np.stack(forecast, -2)
    risk = np.stack(risk, -1)
    mixing = (risk+1e-5)**-2
    mixing /= mixing.sum(-1, keepdims=True)
    anchor = np.take_along_axis(modes, mixing.argmax(-1)[...,None,None], -2)
    modes = aligned(modes, anchor)
    mu = (modes * mixing[..., None]).sum(-2)
    flat = mu*ramp.conj()
    port = np.take_along_axis(flat, abs(flat).argmax(-1)[...,None], -1)
    frame = ramp*unit_phase(port)
    center = mu*frame.conj()/scale[...,None]
    direction = center / np.maximum(np.linalg.norm(center,axis=-1,keepdims=True), EPS)
    rho = np.sqrt((risk*mixing).sum(-1)).clip(.001,.8)
    normalized = frame.conj()/(rho*scale)[...,None]
    recent = np.stack(residuals,-2)
    # [age,B,R,T,M,P]; restore each forecast's common phase before subtraction.
    original_modes = np.stack(forecast,-2)
    rot = unit_phase((original_modes.conj()*mu[...,None,:]).sum(-1))
    recent = (recent*rot[None,...,None]*mixing[None,...,None]).sum(-2)
    temporal = x.transpose(0,2,3,1,4)/scale[...,None,None]
    omega = unit_phase((temporal[...,1:,:]*temporal[...,:-1,:].conj()).sum(axis=(-1,-2)))
    temporal = temporal*(omega[...,None]**np.arange(24,0,-1))[...,None]*frame.conj()[...,None,:]
    extra = np.concatenate([ri(v*normalized) for v in recent] +
                           [ri((modes-mu[...,None,:])*normalized[...,None,:])], -1)
    scalars = np.stack([np.log(rho)/6,grouping%5/4,grouping//5,omega.real,omega.imag],-1)
    values = np.concatenate([ri(temporal),ri(center),np.arcsinh(extra),mixing,scalars],-1)
    meta = np.stack([np.log(scale),np.log(rho),grouping%5/4],-1)
    return values.astype("float32"),mu,frame,scale,rho,direction,meta


def prepare(split):
    start = perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = {}
    for i,route in enumerate(load_routes(split)):
        fs = route.frames[::4] if split == "train" else route.frames
        x = batch(route,24,fs)
        f,mu,frame,scale,rho,d,meta = features(x)
        truth = aligned(route.h[fs].astype(complex),mu)
        norm = lambda z: np.linalg.norm(z,axis=-1,keepdims=True)
        ideal = truth * norm(mu)/np.maximum(norm(truth), EPS)
        den = (scale*rho)[...,None]
        target = tangent((ideal-mu)*frame.conj()/den,d)
        error = (truth-mu)*frame.conj()/den
        ids = np.column_stack([np.full(len(fs),route.map_id),np.full(len(fs),route.route_id),fs])
        values = dict(f=f,y=target.astype("complex64"),d=d.astype("complex64"),
                      error=error.astype("complex64"),meta=meta.astype("float32"),ids=ids)
        if split == "dev":
            values.update(mu=mu,frame=frame,scale=scale,rho=rho)
        for k,v in values.items():
            rows.setdefault(k,[]).append(v)
        if i and i%64==0:
            print(split, i, flush=True)
    np.savez(OUT/f"{split}.npz",**{k:np.concatenate(v) for k,v in rows.items()})
    write_json(OUT/f"{split}-prep.json",dict(protocol=PROTOCOL_ID,k=24,split=split,
               frames=sum(map(len,rows["f"])),stride=4 if split=="train" else 1,
               source_sha256=file_digest(Path(__file__)),seconds=perf_counter()-start))


class DirectionNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                                    nn.Linear(96,64),nn.SiLU(),nn.Linear(64,8))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, direction):
        residual = torch.view_as_complex(self.layers(x).reshape(-1,4,2).contiguous())
        return residual-direction*(residual*direction.conj()).sum(-1,keepdim=True)


def fit(seed, epochs=12):
    start=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    with np.load(OUT/"train.npz") as z:
        x=torch.from_numpy(z["f"]).flatten(0,2)
        y=torch.from_numpy(z["y"]).flatten(0,2)
        d=torch.from_numpy(z["d"]).flatten(0,2)
    active=torch.nonzero(d.abs().sum(1)>0).flatten()
    net=DirectionNet(x.shape[-1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    history=[]
    for ep in range(epochs):
        if ep==epochs//2:
            opt.param_groups[0]["lr"]*=.4
        losses=[]
        for it in active[torch.randperm(len(active))].split(2048):
            pred=net(x[it],d[it])
            loss=F.smooth_l1_loss(torch.view_as_real(pred),torch.view_as_real(y[it]),beta=.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    folder=OUT/f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    torch.save(net.state_dict(),folder/"net.pt")
    write_json(folder/"fit.json",dict(protocol=PROTOCOL_ID,seed=seed,epochs=epochs,train_frames=len(x)//64,
               valid_links=len(active),link_draws=epochs*len(active),features=x.shape[-1],
               net_sha256=file_digest(folder/"net.pt"),source_sha256=file_digest(Path(__file__)),
               parameters=sum(p.numel() for p in net.parameters()),seconds=perf_counter()-start,
               training_curve=history,device="CPU, two PyTorch threads"))


@torch.inference_mode()
def correction(network, features, direction):
    x=torch.from_numpy(features).flatten(0,2)
    d=torch.from_numpy(direction.astype("complex64")).flatten(0,2)
    delta=torch.cat([network(a,b) for a,b in zip(x.split(8192),d.split(8192))]).numpy()
    delta*=np.minimum(1.,4/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),EPS))
    return delta.reshape(direction.shape).astype(np.complex128)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["train-data","dev-data","fit"])
    cli.add_argument("--seeds",nargs="+",type=int,default=[0])
    args=cli.parse_args()
    if args.action=="fit":
        for s in args.seeds:
            fit(s)
    else:
        prepare(args.action.split("-")[0])
