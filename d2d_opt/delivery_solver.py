"""Single-request conditional WMMSE on GPU, from complete K8 CPU CSI to a CPU beam."""
import argparse
import ctypes
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import aggregate, save_npz, write_json
from d2d_history.baseline_predictor import conditional_covariance
from d2d_history.baseline_solver import draws
from d2d_history.data import PROTOCOL_ID, load_routes, history
from d2d_history.statistics import paired_maps
from .predict_doppler import predict as forecast
from .predict_risk import posterior as risk_posterior

CAL = ROOT / 'results/optimization-v2/prediction/k8-fb-4-1e-05'
OUT = ROOT / 'results/optimization-v2/delivery/solver'
KERNEL = Path(__file__).with_name('delivery_eigen.cu')


class FourPort:
    def __init__(self):
        source = KERNEL.read_text()
        self.minimize = torch.cuda._compile_kernel(source, 'unit_sphere4')
        libname = Path(torch.__file__).parent/'lib'/'cusolver64_12.dll'
        self.library = ctypes.CDLL(str(libname))
        self.handle = ctypes.c_void_p()
        self.info = ctypes.c_void_p()
        self.check(self.library.cusolverDnCreate(ctypes.byref(self.handle)))
        self.check(self.library.cusolverDnCreateSyevjInfo(ctypes.byref(self.info)))
        self.work = {}

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f'cuSOLVER returned {rc}')

    def eig(self, a):
        if a.dtype != torch.complex128 or a.shape[-2:] != (4,4):
            raise ValueError('Jacobi solver needs complex128 Hermitian 4 by 4')
        a = a.transpose(-1,-2).contiguous().clone()
        n = a.numel() // 16
        s = torch.empty(a.shape[:-1], device=a.device, dtype=torch.float64)
        info = torch.empty(n,device=a.device,dtype=torch.int32)
        ptr = lambda x:ctypes.c_void_p(x.data_ptr())
        self.check(self.library.cusolverDnSetStream(self.handle,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)))
        args = (self.handle,1,0,4,ptr(a),4,ptr(s))
        if n not in self.work:
            size = ctypes.c_int()
            self.check(self.library.cusolverDnZheevjBatched_bufferSize(*args,ctypes.byref(size),self.info,n))
            self.work[n] = size.value
        workspace = torch.empty(self.work[n],device=a.device,dtype=a.dtype)
        self.check(self.library.cusolverDnZheevjBatched(*args,ptr(workspace),self.work[n],ptr(info),self.info,n))
        return s,a.transpose(-1,-2).contiguous()

    def sphere(self, a, b):
        s,u = self.eig(a)
        b = b.contiguous()
        n = b.numel()//4
        beam = torch.empty_like(b)
        self.minimize(grid=((n+31)//32,1,1),block=(32,1,1),args=[s,u,b,beam,n])
        return beam


def unit(w):
    mag = torch.linalg.vector_norm(w,dim=-1,keepdim=True)
    fallback = torch.zeros_like(w)
    fallback[...,0] = 1
    return torch.where(mag>0, w/mag.clamp_min(1e-100), fallback)


@lru_cache(maxsize=None)
def sobol_normals(n_draws):
    eye = np.broadcast_to(np.eye(4),(1,8,8,4,4))
    return draws(np.zeros((1,8,8,4),complex),eye,n_draws)[0].conj()


def features(obs, weight, noise, prior, n_draws, risk=False,params=('fb',4,1e-5),transfer=None):
    x = obs[None]
    scale = TX_POWER/noise
    if transfer is not None:
        from .predict_transfer import design,correction
        coef,beta=transfer
        mean,g,ramp,peak,features=design(x)
        mean+=beta*correction(features,g,coef,ramp,peak)
        covariance=prior[g]*ramp.conj()[..., :,None]*ramp[...,None,:]*peak[...,None,None]**2
    elif risk:
        mean,covariance = risk_posterior(x,params,prior)
    else:
        mean,covariance = forecast(x,params),conditional_covariance(x,prior)
    mean = mean*np.sqrt(scale)
    covariance = covariance*scale
    s,u = np.linalg.eigh(covariance[0])
    root = (u*np.sqrt(s.clip(min=0))[...,None,:])@u.conj().swapaxes(-1,-2)
    sampled = mean[0]+np.einsum('rtij,drtj->drti',root,sobol_normals(n_draws)).conj()
    return tuple(np.ascontiguousarray(v) for v in (mean[0],covariance[0],sampled,weight.astype(np.float64)))


class GPUWMMSE:
    def __init__(self, algebra, spec, protect, top, steps):
        self.algebra = algebra
        self.ix = torch.arange(8,device='cuda')
        self.cross = 1.-torch.eye(8,device='cuda')
        subsets = [s for n in (2,3,4,5) for s in combinations(range(8),n)]
        self.mask = torch.tensor([[i in s for i in range(8)] for s in subsets],device='cuda')
        self.protect = protect
        self.top = top
        rng = np.random.default_rng(1719)
        rnd = [rng.normal(size=(8,4))+1j*rng.normal(size=(8,4)) for _ in range(top)]
        self.random = unit(torch.from_numpy(np.asarray(rnd).reshape(-1,8,4)).cuda())
        self.steps = steps
        self.inputs = tuple(torch.from_numpy(v).cuda() for v in spec)
        self.host = tuple(torch.empty_like(x,device='cpu',pin_memory=True) for x in self.inputs)
        self.send = torch.empty((8,4),dtype=torch.complex128,pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.solve(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph,stream=stream):
            self.output = self.solve(*self.inputs)

    def starts(self, mu, cov, weights):
        ix = self.ix
        direct = mu[ix,ix].conj()
        cross_mu = mu*self.cross[...,None]
        leak = cross_mu.transpose(0,1)
        cross = leak.mH @ leak
        val,vec = self.algebra.eig(cross)
        def regularized(values,vectors):
            coords = vectors.mH @ direct.unsqueeze(-1)
            return unit((vectors @ (coords/(1+values.clamp_min(0).unsqueeze(-1)))).squeeze(-1))
        conventional = torch.stack([unit(direct),regularized(val,vec)])
        if not self.protect:
            return torch.cat([conventional,self.random])
        q = mu.conj().unsqueeze(-1)*mu.unsqueeze(-2) + cov
        outgoing = q*self.cross[...,None,None]
        a = ((self.mask*weights).to(mu.dtype) @ outgoing.flatten(1)).reshape(-1,8,4,4)
        val,vec = self.algebra.eig(a)
        matched = regularized(val,vec)
        null = torch.where(self.mask[...,None],matched,vec[...,0])
        candidates = torch.cat([matched,null])
        # Exclude desired power before summing interference to avoid cancellation.
        r = torch.einsum('rtp,ktp->krt',mu,candidates)
        err = torch.einsum('ktp,rtpq,ktq->krt',candidates.conj(),cov,candidates).real.clamp_min(0)
        signal = r[:,ix,ix].abs().square()
        powers = r.abs().square()*self.cross+err
        value = (weights*torch.log1p(signal/(1+powers.sum(-1)))).sum(-1)
        selected = candidates[torch.topk(value,self.top).indices]
        return torch.cat([conventional,selected])

    def terms(self, h, weights, w):
        rx = torch.einsum('drtp,ktp->kdrt',h,w)
        y = rx.diagonal(dim1=-2,dim2=-1)
        desired = y.abs().square()
        power = rx.abs().square()*self.cross
        interf = 1 + power.sum(-1)
        value = (weights*torch.log1p(desired/interf)).sum(-1).mean(-1)
        return value,weights*desired/(interf*(interf+desired)),weights*y/interf

    def solve(self, mu,cov,h,weights):
        w = self.starts(mu,cov,weights)
        n,d = len(w),len(h)
        hdir = h[:,self.ix,self.ix,:].conj()
        gram = (h.conj().unsqueeze(-1)*h.unsqueeze(-2)).reshape(d*8,-1)/d
        value,price,drive = self.terms(h,weights,w)
        starts = torch.arange(n,device=h.device)
        for _ in range(self.steps):
            a = (price.flatten(1).to(h.dtype) @ gram).reshape(n,8,4,4)
            b = torch.einsum('kdt,dtp->ktp',drive,hdir)/d
            base = self.algebra.sphere(a,b)
            options = torch.cat([w,base,unit(3*base-2*w)],dim=0)
            value,price,drive = self.terms(h,weights,options)
            pick = value.reshape(3,n).argmax(0)*n+starts
            w,value,price,drive = options[pick],value[pick],price[pick],drive[pick]
        return (w[value.argmax().reshape(1)][0]*np.sqrt(TX_POWER)).contiguous()

    def __call__(self, features):
        for src,host,gpu in zip(features,self.host,self.inputs,strict=True):
            np.copyto(host.numpy(),src)
            gpu.copy_(host,non_blocking=True)
        self.graph.replay()
        self.send.copy_(self.output,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.send.numpy().copy()


def run(args):
    torch.set_num_threads(1)
    cal = CAL.with_name(CAL.name+'-backtest-risk') if args.risk else CAL
    if args.policy:
        cal=CAL.with_name(args.policy)
    with np.load(cal/'calibration.npz') as p:
        prior = p['covariance']*p['inflation']
        transfer=(p['coef'],float(p['beta'])) if 'coef' in p.files else None
    if args.policy:
        args.risk=len(prior)==60
    dev = load_routes('dev')
    registered = json.loads((cal/'summary.json').read_bytes())
    if registered.get('calibration_sha256',file_digest(cal/'calibration.npz'))!=file_digest(cal/'calibration.npz'):
        raise ValueError('Frozen training calibration changed')
    algebra = four_port()
    with np.load(cal/'dev-posterior.npz') as p:
        ref_mu,ref_cov = p['mean'],p['covariance']
        ref_keys = np.column_stack([p[x] for x in ('map_id','route','frame')])
    setup = perf_counter()
    def encode(r,f):
        return features(history(r.h,f,registered['k']),r.weights,r.noise_w,prior,args.draws,len(prior)==60,
                        registered['params'],transfer)
    first = dev[0]
    solver = GPUWMMSE(algebra,encode(first,first.frames[0]),args.protected,args.top,args.steps)
    for f in first.frames[:24]:
        solver(encode(first,f))
    setup = perf_counter()-setup
    keys,beams,latency,scores = [],[],[],[]
    max_mu = max_cov = 0.
    for r in dev:
        for f in r.frames:
            j = len(keys)
            start = perf_counter()
            data = encode(r,f)
            w = solver(data)
            latency.append(1000*(perf_counter()-start))
            factor = TX_POWER/r.noise_w
            expected_key = tuple(ref_keys[j])
            key = (r.map_id,r.route_id,int(f))
            if expected_key!=key:
                raise ValueError('Posterior verification keys differ')
            max_mu = max(max_mu, float(abs(data[0]/np.sqrt(factor)-ref_mu[j]).max()))
            max_cov = max(max_cov,float(abs(data[1]/factor-ref_cov[j]).max()))
            keys.append(key)
            beams.append(w)
            scores.append(score_physical(r.h[f:f+1],w[None],r.weights,r.noise_w)[1][0])
            if args.limit and len(keys)>=args.limit:
                break
        if args.limit and len(keys)>=args.limit:
            break
    keys=np.asarray(keys)
    score=aggregate(keys[:,0],keys[:,1],np.asarray(scores))
    quant=np.percentile(latency,[50,95,99])
    row=dict(protocol=PROTOCOL_ID,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             policy=cal.name,k=registered['k'],params=registered['params'],
             scope='CPU complete history window, frozen causal posterior, draws, GPU transfer/graph, CPU beam ready',
             args=vars(args),calls=len(keys),setup_with_24_warmups_s=setup,
             p50_ms=quant[0],p95_ms=quant[1],p99_ms=quant[2],
             on_time_rate=float(np.mean(np.array(latency)<=12)),max_abs_physical_mean_diff=max_mu,
             max_abs_physical_cov_diff=max_cov,**score,
             source_sha256=file_digest(Path(__file__)),kernel_sha256=file_digest(KERNEL),
             calibration_sha256=file_digest(cal/'calibration.npz'))
    if not args.limit:
        row['paired_vs_high_budget']=paired_maps([score['map_wsr']],registered['map_wsr'])
    label=f'{"risk" if args.risk else "plain"}-{"protected" if args.protected else "ordinary"}-d{args.draws}-t{args.top}-s{args.steps}'
    location=OUT/('probe' if args.limit else 'full')/label
    if args.policy:
        location=OUT/'policies'/args.policy/('probe' if args.limit else 'full')/label
    location.mkdir(parents=True,exist_ok=True)
    save_npz(location/'frames.npz',keys=keys,beam=np.stack(beams),latency_ms=latency,wsr=scores)
    write_json(location/'summary.json',row)
    print(label,len(keys),score['mean_wsr_bit_s_hz'],quant,row['on_time_rate'],flush=True)

@lru_cache(maxsize=1)
def four_port():
    return FourPort()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protected',action='store_true')
    p.add_argument('--risk',action='store_true')
    p.add_argument('--policy',help='frozen policy directory under results/optimization-v2/prediction')
    p.add_argument('--draws',type=int,default=16)
    p.add_argument('--top',type=int,default=4)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--plans',nargs='+',help='repeat policies in one process as risk/protect/draws/steps, with 0 or 1 flags')
    args=p.parse_args()
    plans = args.plans
    del args.plans
    if plans:
        for policy in plans:
            risk,protect,args.draws,args.steps=map(int,policy.split('/'))
            args.risk,args.protected=bool(risk),bool(protect)
            run(args)
    else:
        run(args)
