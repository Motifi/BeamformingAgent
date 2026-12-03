"""Protected-receiver beam initializations and conditional fixed-power WMMSE."""
from itertools import combinations

import numpy as np

from d2d_history.baseline_solver import draws, sphere, unit
from d2d_beamforming.metrics import TX_POWER

IDS = np.arange(8)


class ConditionalObjective:
    def __init__(self, mu, cov, weights, count, samples=None):
        self.h = draws(mu, cov, count) if samples is None else np.asarray(samples,np.complex128)
        if self.h.shape!=(len(mu),count,8,8,4): raise ValueError('Invalid channel draw axes')
        self.weights = weights[:,None,None,:]
        n = len(mu)
        self.count = count
        self.link = self.h.transpose(0,3,1,2,4).reshape(n,8,count*8,4)
        self.matched = self.h[:,:,IDS,IDS].conj().transpose(0,2,1,3)
        self.upper = np.triu_indices(4)
        i,j = self.upper
        tri = self.h[...,i].conj()*self.h[...,j]
        self.outer = np.ascontiguousarray(tri).view(np.float64).reshape(n,count*8,-1)

    def evaluate(self,w,gradient=True):
        n,k = w.shape[:2]
        received = (self.link @ w.transpose(0,2,3,1)).reshape(n,8,self.count,8,k).transpose(0,4,2,3,1)
        desired = received.diagonal(axis1=-2,axis2=-1)
        signal = abs(desired)**2
        power = abs(received)**2
        power[...,IDS,IDS] = 0.
        denom = 1.+power.sum(-1)
        value = (self.weights*np.log1p(signal/denom)).sum(-1).mean(-1)/np.log(2.)
        if not gradient:
            return value
        return value,self.weights*signal/(denom*(denom+signal)),self.weights*desired/denom

    def trajectories(self,w,marks,all_starts=False):
        n,k = w.shape[:2]
        value,price,drive = self.evaluate(w)
        for step in range(max(marks)+1):
            if step in marks:
                best=value.argmax(1)
                if all_starts:
                    yield step,np.sqrt(TX_POWER)*w,value
                else:
                    yield step,np.sqrt(TX_POWER)*w[np.arange(n),best],value[np.arange(n),best]
            if step==max(marks):
                break
            pack=(price.reshape(n,k,-1) @ self.outer/self.count).reshape(n,k,8,-1,2)
            tri=np.ascontiguousarray(pack).view(np.complex128)[...,0]
            a=np.empty((n,k,8,4,4),complex)
            i,j=self.upper
            a[...,i,j],a[...,j,i]=tri,tri.conj()
            b=(drive.transpose(0,3,1,2) @ self.matched).transpose(0,2,1,3)/self.count
            candidate=sphere(a,b)
            trial=unit(3*candidate-2*w)
            for next_w in (candidate,trial):
                score,pr,dr=self.evaluate(next_w)
                take=score>value
                w=np.where(take[...,None,None],next_w,w)
                price=np.where(take[...,None,None],pr,price)
                drive=np.where(take[...,None,None],dr,drive)
                value=np.maximum(value,score)


def protected_candidates(mu,cov,weights):
    """Each unserved Tx still transmits with full power, steering away from protected Rx."""
    n=len(mu)
    gram=mu[..., :,None].conj()*mu[...,None,:]+cov
    gram[:,IDS,IDS]=0.
    masks=[]
    for size in (2,3,4,5):
        for subset in combinations(range(8),size):
            mask=np.zeros(8)
            mask[list(subset)]=1.
            masks.append(mask)
    masks=np.asarray(masks)
    a=((masks[None]*weights[:,None]) @ gram.reshape(n,8,-1)).reshape(n,-1,8,4,4)
    eigen,vec=np.linalg.eigh(a)
    direct=mu[:,None,IDS,IDS,:].conj()
    co=vec.conj().swapaxes(-1,-2) @ direct[...,None]
    matched=unit((vec @ (co/(1.+np.maximum(eigen,0.)[...,None])))[...,0])
    # For unprotected transmitters try both serving themselves and minimizing leakage alone.
    null=np.where(masks[None,:,:,None].astype(bool),matched,vec[...,0])
    return np.concatenate([matched,null],axis=1)


def top_candidates(obj, candidates, top):
    scores=np.concatenate([obj.evaluate(candidates[:,i:i+16],False)
                           for i in range(0,candidates.shape[1],16)],axis=1)
    order=np.argsort(-scores,axis=1,kind='stable')[:,:top]
    return candidates[np.arange(len(candidates))[:,None],order]


def conventional(mu):
    direct=mu[:,IDS,IDS].conj()
    cross=mu.copy()
    cross[:,IDS,IDS]=0.
    leak=cross.transpose(0,2,1,3)
    reg=np.linalg.solve(leak.conj().swapaxes(-1,-2) @ leak+np.eye(4),direct[...,None])[...,0]
    return np.stack([unit(direct),unit(reg)],axis=1)
