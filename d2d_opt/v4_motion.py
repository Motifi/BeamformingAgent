"""Leave-one-transmitter-out receiver motion state and a gauge-equivariant tangent correction."""
import numpy as np
import torch
from torch import nn


def norm(z):
    return np.linalg.norm(z,axis=-1,keepdims=True)


def unit(z):
    return z/np.maximum(norm(z),1e-18)


def align(z,ref):
    dot=(z.conj()*ref).sum(-1,keepdims=True)
    phase=np.divide(dot,np.abs(dot),out=np.ones_like(dot),where=abs(dot)>1e-18)
    return z*phase


def tangent(z,u):
    return z-(z*u.conj()).sum(-1,keepdims=True)*u


def ri(z):
    return np.stack([z.real,z.imag],axis=-1).reshape(*z.shape[:-1],-1)


def context(state):
    # Seven observed transmitters per target receiver/target-Tx pair. Slopes of a ULA give
    # one directional cosine. The omitted transverse sign is ambiguous for reflected rays.
    ix=np.arange(8);others=np.stack([ix[ix!=target] for target in ix])
    s=state[:,:,others]
    active=s[...,0]>0
    coherence=s[...,1]*s[...,2]
    confidence=active*(.1+.9*coherence)
    wt=confidence/np.maximum(confidence.sum(-1,keepdims=True),1e-15)
    fields=s[...,1:]
    mean=(wt[...,None]*fields).sum(-2)
    std=np.sqrt(np.maximum((wt[...,None]*fields**2).sum(-2)-mean**2,0))
    angle=s[...,3]
    transverse=np.sqrt(np.maximum(1-angle**2,0))
    A=np.stack([np.ones_like(angle),angle,transverse,angle*transverse],-1)
    ah=A.swapaxes(-1,-2)*wt[...,None,:]
    matrix=ah@A+.08*np.eye(4)
    rhs=s[..., [4,5,6,7]]
    coef=np.linalg.solve(matrix,ah@rhs)
    peaks=np.max(np.where(active[...,None],abs(rhs),0),axis=-2)
    return np.concatenate([mean,std,coef.reshape(*coef.shape[:-2],-1),peaks,active.mean(-1,keepdims=True)],-1)


def describe(history,center):
    """Inputs are chronological B×24×Rx×Tx×port and a causal row forecast in the same units."""
    if history.shape[1:]!=(24,8,8,4) or center.shape!=(len(history),8,8,4):
        raise ValueError('Expected full complex K24 rows, Rx then Tx')
    h=history.transpose(0,2,3,1,4).astype(np.complex128)
    u=unit(center)
    amplitude=norm(h)[...,0]
    peak=amplitude.max(-1)
    h=h/np.maximum(peak[...,None,None],1e-18)
    z=unit(h)
    features=[];angles=[];speeds=[];spreads=[];coherences=[]
    for w in (4,8,16,24):
        a=h[...,-w:,:]
        energy=(abs(a)**2).sum(axis=(-1,-2)).clip(1e-15)
        spatial=(a[...,1:]*a[...,:-1].conj()).sum(axis=(-1,-2))*4/(3*energy)
        temporal=(a[...,1:,:]*a[...,:-1,:].conj()).sum(axis=(-1,-2))/np.sqrt(
            (abs(a[...,1:,:])**2).sum((-1,-2))*(abs(a[...,:-1,:])**2).sum((-1,-2))).clip(1e-15)
        fft=np.fft.fft(a*np.hanning(w)[...,None],n=32,axis=-2)
        spec=(abs(fft)**2).sum(-1)
        freq=(np.fft.fftfreq(32)*2)[None,None,None,:]
        power=spec/np.maximum(spec.sum(-1,keepdims=True),1e-18)
        second=np.sqrt((power*freq**2).sum(-1))
        ss=np.angle(spatial)/np.pi;dt=np.angle(temporal)/np.pi
        gap=np.sqrt(np.maximum(1-np.minimum(1,abs(temporal))**2,0))
        features.extend([spatial.real,spatial.imag,temporal.real,temporal.imag,second,gap])
        angles.append(ss);speeds.append(dt);coherences.append((abs(spatial).clip(0,1),abs(temporal).clip(0,1)));spreads.append(second)
    def angle_delta(a,b):return np.angle(np.exp(1j*np.pi*(a-b)))/np.pi
    state=np.stack([peak>1e-15,*coherences[-1],angles[-1],speeds[1],speeds[-1],spreads[-1],
                    angle_delta(speeds[0],speeds[2]),angle_delta(angles[0],angles[2]),spreads[0],spreads[2]],-1)
    ctx=context(state)
    aligned=align(z,u[...,None,:]);offset=tangent(aligned,u[...,None,:])
    speed=norm(tangent(z[...,-1,:],z[...,-2,:]))[...,0]
    recent=np.sqrt(np.mean(norm(tangent(z[...,-5:,:],z[...,-6:-1,:]))[...,0]**2,-1))
    step=(.22*recent+.08*speed+.002).clip(.002,.35)
    v=offset[...,-1,:];prev=offset[...,-2,:];old=offset[...,-3,:]
    candidates=[v,v-prev,v-2*prev+old,(v-offset[...,-5,:])/4,(v-offset[...,-9,:])/8,
                offset[...,-4:,:].mean(-2)-offset[...,-8:-4,:].mean(-2),
                tangent(1j*np.array([-1.5,-.5,.5,1.5])*u,u)*step[...,None],
                tangent(np.array([1.,-1.,-1.,1.])*u,u)*step[...,None]]
    basis=np.stack(candidates,-2)/step[...,None,None]
    basis=basis/np.maximum(1.,norm(basis)/3)
    features.extend([speed,recent,step,np.log1p(peak),norm(v)[...,0],
                     np.log1p(norm(center)[...,0]/np.maximum(peak,1e-18)),
                     np.broadcast_to(np.eye(8),(len(h),8,8)),angle_delta(angles[0],angles[-1])])
    invariant=np.stack([np.sum(basis[...,j,:]*basis[...,0,:].conj(),axis=-1) for j in range(len(candidates))],-1)
    local=np.concatenate([np.stack(features,-1),ri(invariant),norm(basis)[...,0],state],-1)
    power=amplitude[...,-1]**2
    cross=np.where(np.eye(8,dtype=bool)[None],-1,power)
    strongest=cross.argmax(-1)
    return local.astype('f'),ctx.astype('f'),basis.astype('F'),step.astype('f'),strongest


def shuffled(ctx):
    # A same-frame derangement substitutes a different receiver while preserving direct/cross
    # roles and keeping the query link untouched. No next-frame labels or positions enter.
    return np.roll(ctx,(3,3),axis=(1,2))


class MotionNet(nn.Module):
    def __init__(self,n_local,n_context,n_basis):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(n_local+n_context,80),nn.LayerNorm(80),nn.SiLU(),
                                  nn.Linear(80,48),nn.SiLU(),nn.Linear(48,2*n_basis))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self,x,basis):
        coef=torch.view_as_complex((.5*self.layers(x)).reshape(*x.shape[:-1],-1,2).contiguous())
        return (coef[...,None]*basis).sum(-2)


def change_center(center,step,correction):
    u=unit(center)
    shift=tangent(correction,u)*step[...,None]
    shift=shift/np.maximum(1.,norm(shift)/.35)
    return norm(center)*unit(u+shift)
