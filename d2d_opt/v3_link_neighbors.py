"""Train-only nearest-neighbour prediction of the remaining four-port interference direction."""
from time import perf_counter

import numpy as np
import torch
from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_history.baseline import aggregate,write_json,save_npz
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_direction import OUT as DATA,aligned
from .v3_direction_eval import objective,corrected_center
from .v3_doppler import complex_read,network
from .v3_scenarios import OUT as SOURCE

OUT=SOURCE.parent/'link-neighbors'


def tangent(x,d):
    return x-(x*d.conj()).sum(-1,keepdims=True)*d


def features(z):
    f=z['f'];d=z['d'];risk=np.exp(z['meta'][...,1]).clip(.003,.8)
    x=complex_read(f[...,:192]).reshape(*f.shape[:-1],24,4)
    # Gauges are those of v3_direction's observable phase ramp. Remove temporal common phase for spatial increments.
    end=x[...,-1,:];aligned_x=aligned(x,end[...,None,:]);tangent_x=tangent(aligned_x-end[...,None,:],d[...,None,:])
    past=tangent_x[...,[0,7,11,15,19,21,22],:]/np.maximum(.025,4*risk)[...,None,None]
    flat=past.reshape(*end.shape[:-1],-1)
    return np.concatenate([flat.real.clip(-6,6),flat.imag.clip(-6,6),d.real,d.imag,
                           f[...,200:264].clip(-3,3),np.log(risk)[...,None]],axis=-1).astype('float32')


def read_split(name):
    with np.load(DATA/f'{name}.npz') as z:
        needed=['f','d','meta','ids','error'] if name=='train' else ['f','d','meta','ids','frame','scale','rho']
        return {k:z[k] for k in needed}


def flatten_rows(z,net,supervised):
    old,new=corrected_center(z,net);norm=np.linalg.norm(new,axis=-1,keepdims=True)
    d=new/np.maximum(norm,1e-18);flat=z['meta'][...,0].reshape(-1)
    keep=flat>np.log(1e-17)
    desc=features(z).reshape(len(flat),-1)
    ids=np.repeat(z['ids'][:,0],64)
    direct=np.tile(np.eye(8,dtype=bool).reshape(-1),len(z['ids']))
    y=None
    if supervised:
        truth=aligned(old+z['error'],new)
        scaled=truth*norm/np.maximum(np.linalg.norm(truth,axis=-1,keepdims=True),1e-20)
        y=tangent(scaled-new,d).reshape(-1,4)
        y*=np.minimum(1,4/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-10))
    return dict(desc=desc,d=d.reshape(-1,4),target=y,map=ids,valid=keep,direct=direct,
                risk=np.exp(z['meta'][...,1]).reshape(-1))


def fit_transform(rows,index):
    z=rows['desc'][index];loc=z.mean(0);scale=z.std(0).clip(.08,None)
    z=np.clip((z-loc)/scale,-5,5)
    vals,vec=np.linalg.eigh(z.T@z/len(z));select=np.argsort(-vals)[:32]
    return loc,scale,(vec[:,select]/(vals[select].clip(.03)**.25)).astype('float32')


def neighbour_estimate(bank,idx,query,qidx,transform):
    loc,scale,projection=transform
    project=lambda z:np.ascontiguousarray(np.clip((z-loc)/scale,-5,5)@projection)
    ref=torch.from_numpy(project(bank['desc'][idx])).cuda();q=project(query['desc'][qidx]);norm=(ref*ref).sum(1)
    outputs=[]
    for group in np.array_split(np.arange(len(q)),max(1,int(np.ceil(len(q)/128)))):
        x=torch.from_numpy(q[group]).cuda();dist=(x*x).sum(1)[:,None]+norm[None]-2*(x@ref.T)
        dd,ii=torch.topk(dist,128,largest=False,sorted=True)
        indices=idx[ii.cpu().numpy()];distance=dd.cpu().numpy().clip(0);unique=bank['map'][indices]
        # At most one labelled residual per training map for each individual query link.
        ranks=np.where(unique[:,:,None]==unique[:,None,:],np.arange(128)[None,None,:],128).min(-1)
        mask=ranks==np.arange(128)[None];order=np.argsort(~mask,axis=1,kind='stable')[:,:16]
        pos=np.arange(len(group))[:,None];ix=indices[pos,order];ds=distance[pos,order];valid=mask[pos,order]
        dd=bank['d'][ix];dq=query['d'][qidx[group]][:,None];overlap=(dd.conj()*dq).sum(-1)
        rot=np.divide(overlap,abs(overlap),out=np.zeros_like(overlap),where=abs(overlap)>1e-10)
        residual=tangent(bank['target'][ix]*rot[...,None],dq)
        weight=valid*np.exp(-(ds-ds[:,:1])/np.maximum(ds[:,-1:],.01))
        predictions=[]
        for n in (4,16):
            w=weight[:,:n];predictions.append((residual[:,:n]*w[...,None]).sum(1)/w.sum(1,keepdims=True).clip(1e-7))
        outputs.append(np.stack(predictions,axis=1))
    return np.concatenate(outputs)


def predict(bank,bmask,query,qmask,transform):
    out=np.zeros((len(qmask),2,4),np.complex64)
    for direct in (False,True):
        i=np.flatnonzero(bmask&(bank['direct']==direct));q=np.flatnonzero(qmask&(query['direct']==direct))
        out[q]=neighbour_estimate(bank,i,query,q,transform)
    return out


def main():
    started=perf_counter();torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    seed=0;net=network(seed);train=read_split('train');bank=flatten_rows(train,net,True);del train
    maps=np.unique(bank['map']);calibration=np.isin(bank['map'],maps[::5])&bank['valid'];search=bank['valid']&~calibration
    transform=fit_transform(bank,search);fitted=predict(bank,search,bank,calibration,transform)
    groups=np.digitize(bank['risk'],[.004,.012,.04,.12])+5*bank['direct'];coef=np.zeros((10,2))
    for g in range(10):
        use=calibration&(groups==g)
        if use.sum()<32:continue
        a=fitted[use].transpose(0,2,1).reshape(-1,2);y=bank['target'][use].reshape(-1)
        gram=(a.conj().T@a).real;penalty=np.eye(2)*(.04*np.trace(gram)+1.)
        coef[g]=np.linalg.solve(gram+penalty,(a.conj().T@y).real).clip(-1,2)
    dev=read_split('dev');query=flatten_rows(dev,net,False)
    fitted=predict(bank,bank['valid'],query,query['valid'],transform)
    group=np.digitize(query['risk'],[.004,.012,.04,.12])+5*query['direct']
    canonical=(fitted*coef[group][...,None]).sum(1).reshape(-1,8,8,4)
    correction=canonical*dev['frame']*(dev['scale']*dev['rho'])[...,None]
    folder=OUT/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/'fit.npz',coef=coef,loc=transform[0],scale=transform[1],projection=transform[2])
    save_npz(folder/'dev-correction.npz',ids=dev['ids'],physical=correction)
    with np.load(SOURCE.parent/f'doppler/scenario-control/seed-{seed}/posterior.npz') as z:
        ids=z['ids'];samples=z['samples'][:,1::2];wt=z['weights']
    with np.load(SOURCE.parent/f'mixed-solver/seed-{seed}/candidates.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);beams=z['beam']
    np.testing.assert_array_equal(dev['ids'],ids);values={};offset=0
    for r in load_routes('dev'):
        for fs in np.array_split(r.frames,6):
            sl=slice(offset,offset+len(fs));offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs]);w=wt[sl]
            physical=beams[sl];normalized=physical/np.sqrt(TX_POWER);s=samples[sl]
            shift=correction[sl]*np.sqrt(TX_POWER/r.noise_w)
            # Row phase is the final JointDirections gauge for both the frozen posterior and correction.
            choices={k:objective(s+factor*shift[:,None],w)[0].evaluate(normalized,False).argmax(1) for k,factor in [('unchanged',0.),('train-correction',1.)]}
            for k,index in choices.items():
                beam=physical[np.arange(len(fs)),index];value=score_physical(r.h[fs],beam,r.weights,r.noise_w)[1]
                values.setdefault(k,[]).append(value)
    rows={k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in values.items()}
    result=paired_maps([rows['train-correction']['map_wsr']],rows['unchanged']['map_wsr'])
    write_json(folder/'development.json',dict(seed=seed,frames=624,rows=rows,paired=result,seconds=perf_counter()-started,
               training_maps=len(maps),calibration_maps=len(np.unique(bank['map'][calibration])),training_links=int(bank['valid'].sum())))
    print(result,flush=True)


if __name__=='__main__':main()
