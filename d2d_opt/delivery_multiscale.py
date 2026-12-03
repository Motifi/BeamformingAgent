"""Evaluate distinct time windows of the same AR order together at inference."""
from collections import defaultdict

import torch


def grouped_forward(x,ar,component):
    k=x.shape[-2]
    tasks=defaultdict(list)
    for end in (k,k-1):
        for window,order,ridge in component.SCALES:
            if window>end:
                continue
            for age in (0,1,2):
                hi=end-age
                lo=max(0,hi-window)
                group=(hi-lo,order,ridge)
                if (lo,hi) not in tasks[group]:
                    tasks[group].append((lo,hi))
    fit={}
    for (_,order,ridge),intervals in tasks.items():
        block=torch.cat([x[...,lo:hi,:] for lo,hi in intervals],dim=0)
        predictions=component.bounded_fit(block,order,ridge,ar)
        for (lo,hi),row in zip(intervals,predictions.split(len(x)),strict=True):
            fit[lo,hi,order,ridge]=row

    def combine(end):
        rows,risks=[],[]
        for window,order,ridge in component.SCALES:
            if window>end:
                continue
            rows.append(fit[end-window,end,order,ridge])
            scores=[]
            for age in (1,2):
                hi=end-age
                lo=max(0,hi-window)
                back=fit[lo,hi,order,ridge]
                last=x[...,hi,:]
                residual=last*component.phase(last,back)-back
                peak=x[...,lo:hi,:].abs().square().sum(-1).amax(-1)
                scores.append(residual.abs().square().sum(-1)/peak.clamp_min(1e-30))
            risks.append((2*scores[0]+scores[1])/3)
        stack=torch.stack(rows,dim=-2)
        weights=(-2*(torch.stack(risks,dim=-1)+1e-5).log()).softmax(-1)
        index=weights.argmax(-1,keepdim=True)[...,None].expand(*stack.shape[:-2],1,4)
        reference=stack.gather(-2,index)
        return (stack*component.phase(stack,reference)*weights[...,None]).sum(-2),rows

    mu,rows=combine(k)
    prior,_=combine(k-1)
    alternatives=(rows[-5:]+[mu]*5)[:5]
    return torch.stack([mu,*alternatives],dim=-2),component.group(x,prior)
