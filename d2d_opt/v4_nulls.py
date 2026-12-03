"""Generate unit-power, per-transmitter directions with specified complex leakage fields."""
import numpy as np


NODES=np.arange(8)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-25)


def constrain(rows,anchor,target):
    """Match A w to the requested row fields on the unit sphere while retaining the anchor's nullspace component."""
    inverse=np.linalg.pinv(rows,rcond=1e-6)
    particular=(inverse@target[...,None])[...,0]
    length=np.linalg.norm(particular,axis=-1,keepdims=True)
    particular=particular/np.maximum(length,1.)
    projection=np.eye(4)-inverse@rows
    free=(projection@anchor[...,None])[...,0]
    # With three independent constraints the remaining direction is a single complex line.
    # A numerically orthogonal anchor requires a different representative of that line.
    pivot=projection.diagonal(axis1=-2,axis2=-1).real.argmax(-1)
    fallback=np.take_along_axis(projection,pivot[...,None,None],axis=-1)[...,0]
    free=unit(np.where(np.linalg.norm(free,axis=-1,keepdims=True)>1e-8,free,fallback))
    radius=np.sqrt(np.maximum(0.,1.-np.minimum(length,1.)**2))
    return unit(particular+radius*free)


def codebook(samples,weights,anchors):
    """Use complete normalized channel worlds [B,S,8,8,4] and unit-norm anchors [B,2,8,4]."""
    mean=samples.mean(1)
    if samples.shape[1] < 8:
        raise ValueError('At least eight posterior worlds are needed to generate the null directions')
    centers=np.concatenate([mean[:,None],samples[:,np.arange(8)*samples.shape[1]//8]],axis=1)
    mag=np.linalg.norm(mean,axis=-1);b=len(mean);ncenter=centers.shape[1]
    pool=[anchors];batch=np.arange(b)[:,None,None,None];world=np.arange(ncenter)[None,:,None,None]
    for anchor in anchors.transpose(1,0,2,3):
        field=np.einsum('bsrtp,btp->bsrt',samples,anchor,optimize=True)
        p=abs(field)**2;signal=p.diagonal(axis1=-2,axis2=-1)
        interference=1+np.where(np.eye(8,dtype=bool),0,p).sum(-1)
        priority=(weights[:,None]*signal/(interference*(interference+signal))).mean(1)[:,:,None]*mag**2
        priority[:,NODES,NODES]=-np.inf
        order=np.argsort(-priority,axis=1,kind='stable').transpose(0,2,1)
        for pattern in ((0,),(0,1),(0,1,2),(0,2),(1,2)):
            ix=order[:,:,pattern];rx=ix[:,None];tx=NODES[None,None,:,None]
            norm=np.linalg.norm(centers[batch,world,rx,tx,:],axis=-1,keepdims=True).clip(1e-25)
            rows=centers[batch,world,rx,tx,:]/norm
            ref=mean[np.arange(b)[:,None,None],ix,NODES[None,:,None],:]
            desired=(ref*anchor[:,:,None]).sum(-1)[:,None]/norm[...,0]
            for scale in (0.,1.):
                pool.append(constrain(rows,anchor[:,None],scale*desired))
            # Correct the complex error at center, with both quadratures of the recent uncertainty.
            if len(pattern)<=2:
                old=(rows*anchor[:,None,:,None]).sum(-1)
                for phase in (1j,-1j):pool.append(constrain(rows,anchor[:,None],desired+phase*(old-desired)))
    bank=np.concatenate(pool,axis=1)
    np.testing.assert_allclose((abs(bank)**2).sum(-1),1.,rtol=1e-7,atol=1e-8)
    return bank


def powers(samples,bank):
    return abs(np.einsum('bsrtp,bctp->bcsrt',samples,bank,optimize=True))**2


def world_sweeps(power,weights,starts,passes=2):
    """Greedy per-Tx book search for independent single worlds with one start in each."""
    # [candidate,world,Rx,Tx] -> [world,candidate,Rx,Tx]
    p=power.swapaxes(0,1);world=np.arange(len(p));ix=np.broadcast_to(starts[:,None],(len(p),8)).copy()
    current=np.stack([p[world,ix[:,t],:,t] for t in NODES],axis=-1)
    record=[]
    for i in range(passes):
        for t in (NODES if i%2==0 else NODES[::-1]):
            cross=current.copy();cross[:,NODES,NODES]=0;cross[:,:,t]=0
            other=1+cross.sum(-1)[:,None,:];option=p[:,:,:,t];leak=option.copy();leak[:,:,t]=0
            signal=np.broadcast_to(current.diagonal(axis1=-2,axis2=-1)[:,None],option.shape).copy()
            signal[:,:,t]=option[:,:,t];v=(np.log1p(signal/(other+leak))*weights).sum(-1)
            pick=v.argmax(-1);ix[:,t]=pick;current[:,:,t]=option[world,pick]
        record.append(ix.copy())
    return np.concatenate(record)
