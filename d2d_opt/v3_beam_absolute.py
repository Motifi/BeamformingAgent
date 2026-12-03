"""Compare expanded proposals on the same absolute frozen rate-ranker scale."""
import argparse
from time import perf_counter
import numpy as np
import torch
from d2d_beamforming.simulation import TX_POWER
from d2d_history.baseline import aggregate,save_npz,write_json
from d2d_history.baseline_solver import draws
from d2d_history.statistics import paired_maps
from .predict_doppler import predict
from .rate_rank import Ranker
from .v3_beam import gauge
from .v3_beam_field import FieldGenerator
from .v3_beam_train import INPUTS,OUT,OLD,MODEL,load


def per_rx(p):
    sig=p.diagonal(dim1=-2,dim2=-1)
    leak=p.masked_fill(torch.eye(8,dtype=torch.bool,device=p.device),0)
    a=leak.topk(3,-1).values
    d=leak.sum(-1)
    rate=torch.log2(1+sig/(1+d))
    return torch.stack((sig.log1p(),d.log1p(),a[...,0].log1p(),a[...,1].log1p(),a[...,2].log1p(),rate),-1)


def rate(p):
    sig=p.diagonal(dim1=-2,dim2=-1)
    den=1+p.masked_fill(torch.eye(8,dtype=torch.bool,device=p.device),0).sum(-1)
    return torch.log2(1+sig/den)


@torch.no_grad()
def run(seed):
    name="field-t1536-h9"
    src=OUT/name/f"seed-{seed}"
    dev,ids=load(seed,"dev")
    net=FieldGenerator().cuda().eval()
    net.load_state_dict(torch.load(src/"head.pt",weights_only=True,map_location="cpu"))
    rank=Ranker(58).cuda().eval()
    rank.load_state_dict(torch.load(OLD/"rate-rank-latest24/s512-stride4"/f"seed-{seed}/ranker.pt",weights_only=True,map_location="cpu"))
    with np.load(OUT/"old84"/f"seed-{seed}/frames.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        anchors=z["beam"];old_prediction=z["causal_predicted_wsr"]
    with np.load(OLD/("rank-transfer-"+MODEL)/f"seed-{seed}/hidden-decoded.npz") as z:
        x=z["history_norm"]; mu=z["mean_norm"].astype(complex);cov=z["cov_norm"].astype(complex);wt=z["weights"].astype(float)
        np.testing.assert_array_equal(ids,z["ids"])
    with np.load(src/"expansion/frames.npz") as z:
        old_order=z["anchor_indices"];truth=z["true_wsr"];relative=z["forecast_wsr"]; old_ws=z["wsr_1"]
        np.testing.assert_array_equal(ids,np.stack([z["map_id"],z["route"],z["frame"]],-1))
    clk=perf_counter()
    forecasts=[predict(x[:,-8:],("fb",5,.0001)),predict(x[:,-4:],("fb",3,1e-7)),
               x[:,-1],x[:,-2],x[:,-4],predict(x[:,-8:-1],("fb",4,1e-5))]
    forecasts=torch.tensor(np.stack(forecasts,1),dtype=torch.complex128,device="cuda")
    samples=torch.from_numpy(draws(mu,cov,32)).cuda()
    tab={k:[] for k in ("original","corrected","blend")}
    chosen={k:{n:[] for n in (1,4,12,84)} for k in tab}
    worst=0.;agreement=[]
    for i in range(len(ids)):
        order=old_order[i]
        initial=torch.tensor(anchors[i,order]/np.sqrt(TX_POWER),device="cuda",dtype=torch.complex128)
        inputs=[dev[k][i:i+1].expand(len(order),*dev[k].shape[1:]) for k in INPUTS[:-1]]
        generated,_,state=net(*inputs,initial.to(torch.complex64),supervision=True)
        beams=generated.to(torch.complex128)
        beams[:,0]=initial
        base=torch.as_tensor(mu[i],device=beams.device)
        covariance=torch.as_tensor(cov[i],device=beams.device)
        corrected=base+(state[0]-state[1]).to(beams.dtype)*gauge(base)[None]
        project=lambda u:torch.einsum("srti,ahti->ahsrt",u,beams)
        others=project(forecasts[i]).abs().square()
        ff=[per_rx(others[:,:,j]) for j in range(6)]
        cross=torch.einsum("ahti,rtij,ahtj->ahrt",beams.conj(),covariance,beams).real.clamp_min(0)
        nominal=project(base[None])[:,:,0]
        sampled=project(samples[i])
        shifts=torch.einsum("arti,ahti->ahrt",corrected-base,beams)
        absolute=[]
        for delta in (None,shifts):
            p=nominal.abs().square() if delta is None else (nominal+delta).abs().square()
            sinr=rate(sampled.abs().square() if delta is None else (sampled+delta[:,:,None]).abs().square())
            e=sinr.mean(2);std=sinr.std(2,unbiased=False)
            q=torch.quantile(sinr,torch.tensor([.1,.9],dtype=sinr.dtype,device=sinr.device),dim=2)
            f=torch.cat([per_rx(p),*ff[:5],per_rx(cross),per_rx(p+cross),ff[5]-ff[2],
                         torch.stack([e,std,q[0],q[1]],-1)],-1).float()
            absolute.append((rank(f,e.float())*inputs[-1][:,None]).sum(-1).cpu().numpy())
        pair=np.stack(absolute)
        worst=max(worst,float(abs(pair[0,:,0]-old_prediction[i,order]).max()))
        agreement.append(int(pair[0,:,0].argmax()==0))
        for mode,est in zip(tab,(*absolute,pair.mean(0))):
            tab[mode].append(est)
            for n in chosen[mode]:
                ind=np.unravel_index(est[:n].argmax(),est[:n].shape)
                chosen[mode][n].append((beams[ind].cpu().numpy()*np.sqrt(TX_POWER),*ind))
    if np.mean(agreement)<.99 or worst>.001:
        raise ValueError(f"Original absolute ranker differs on old anchors {worst} / {np.mean(agreement)}")
    agg=lambda v:aggregate(ids[:,0],ids[:,1],v)
    ref=agg(truth[:,0,0])
    report=dict(seed=seed,seconds=perf_counter()-clk,max_old_score_difference=worst,old_decision_agreement=float(np.mean(agreement)),methods={})
    data=dict(map_id=ids[:,0],route=ids[:,1],frame=ids[:,2])
    for mode,values in tab.items():
        data[mode]=np.stack(values)
        report["methods"][mode]={}
        for n,collected in chosen[mode].items():
            beam,j,h=zip(*collected)
            real=truth[np.arange(len(ids)),j,h]
            summary=agg(real)
            report["methods"][mode][str(n)]=dict(wsr=summary,paired_old=paired_maps([summary["map_wsr"]],ref["map_wsr"]))
            data[f"{mode}_{n}_wsr"]=real;data[f"{mode}_{n}_beam"]=beam
            data[f"{mode}_{n}_choice"]=np.stack([j,h],-1)
    dest=src/"absolute";dest.mkdir(exist_ok=True)
    save_npz(dest/"frames.npz",**data);write_json(dest/"summary.json",report)
    print(seed,report["old_decision_agreement"],{k:{n:round(v["wsr"]["mean_wsr_bit_s_hz"],4) for n,v in vals.items()} for k,vals in report["methods"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    a=p.parse_args()
    for seed in a.seeds:run(seed)
