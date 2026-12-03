"""Decompose each physical rate gain into signal and interference effects on common frames."""
import argparse
import numpy as np
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_report import OUT


def cross_direction_correlation(first,second):
    """Cosine squared in the four-port row subspace, weighted by latest received cross-link power."""
    a=first.astype(complex);b=second.astype(complex)
    p=(abs(a)**2).sum(-1);q=(abs(b)**2).sum(-1);cross=~np.eye(8,dtype=bool)
    weight=q*cross*(p>0)
    overlap=abs((a.conj()*b).sum(-1))**2
    corr=np.divide(overlap,p*q,out=np.zeros_like(p),where=p*q>0).clip(0,1)
    return (corr*weight).sum((-1,-2))/weight.sum((-1,-2)).clip(1e-60)


def powers(h,w,noise):
    p=abs(np.einsum('brtp,btp->brt',h.astype(complex),w.astype(complex)))**2/noise
    return p.diagonal(axis1=-2,axis2=-1).copy(),np.where(np.eye(8,dtype=bool),0,p).sum(-1)


def run(candidate,control,candidate_field=None,control_field=None,report='attribution'):
    train=load_routes('train')
    train_rho=np.concatenate([cross_direction_correlation(r.h[r.frames-2],r.h[r.frames-1]) for r in train]);del train
    threshold=np.quantile(train_rho,[.25,.5,.75]);dev=load_routes('dev')
    keys=np.array([(r.map_id,r.route_id,f) for r in dev for f in r.frames]);assert len(keys)==624
    rho=np.concatenate([cross_direction_correlation(r.h[r.frames-2],r.h[r.frames-1]) for r in dev]);bins=np.digitize(rho,threshold)
    reference=np.concatenate([cross_direction_correlation(r.h[r.frames-1],r.h[r.frames]) for r in dev])
    cuts={'all':np.ones(len(keys),bool),**{f'quartile-{i+1}':bins==i for i in range(4)},'rho-at-least-.99':rho>=.99}
    seed_rows={};files=[]
    for seed in (0,1,2):
        paths=[OUT/x.format(s=seed,branch='' if seed==0 else f'seed-{seed}/') for x in (candidate,control)];issued=[]
        for path,field in zip(paths,(candidate_field,control_field),strict=True):
            with np.load(path,allow_pickle=False) as z:
                saved=z['ids'] if 'ids' in z else np.stack([z[k] for k in ('map_id','route','frame')],axis=-1)
                np.testing.assert_array_equal(keys,saved);prefix='' if field is None else field+'_'
                issued.append((z[prefix+'beam'],z[prefix+'wsr']))
        files.append({str(p.relative_to(OUT)):file_digest(p) for p in paths});flat=[];offset=0
        for r in dev:
            sl=slice(offset,offset+len(r.frames));offset=sl.stop;h=r.h[r.frames]
            (ms,mi),(bs,bi)=[powers(h,w[sl],r.noise_w) for w,_ in issued]
            def rate(s,i):return (np.log1p(s/(1+i))*r.weights/np.log(2)).sum(-1)
            mm,bb,mb,bm=rate(ms,mi),rate(bs,bi),rate(ms,bi),rate(bs,mi)
            for v,(_,orig) in zip([mm,bb],issued,strict=True):np.testing.assert_allclose(v,orig[sl],rtol=2e-7,atol=3e-6)
            signal=.5*(mb-bb+mm-bm);interference=.5*(bm-bb+mm-mb)
            np.testing.assert_allclose(signal+interference,mm-bb,atol=2e-13,rtol=0)
            flat.append(np.stack([mm,bb,signal,interference],axis=-1))
        flat=np.concatenate(flat)
        for cut,sel in cuts.items():
            if not sel.any():continue
            tables=seed_rows.setdefault(cut,[])
            tables.append({k:aggregate(*keys[sel,:2].T,flat[sel,j]) for j,k in enumerate(('model','control','signal','interference'))})
    result={};lines=['# 高相关窗口内的真实速率收益','','同一窗口上，将方法和对照的接收信号功率与总干扰功率互换，取两种替换顺序的平均。每个接收机上两项之和严格等于真实速率差。分组由发送前最后两个完整 CSI 的四端口行方向相关度决定，只考虑两次均有信号的交叉链路，并按最新链路功率加权。四分位阈值来自 160 张训练图的 12,480 帧。', '',
        '| 历史相关度分组 | 开发帧 / 路线 / 地图 | 模型 | WMMSE | WSR 差 [95%] | 直达信号项 | 干扰项 |','|---|---|---:|---:|---|---:|---:|']
    for name,rows in seed_rows.items():
        sel=cuts[name];maps=rows[0]['model']['map_wsr'];base={m:np.mean([row['control']['map_wsr'][m] for row in rows]) for m in maps}
        diff=paired_maps([r['model']['map_wsr'] for r in rows],base)
        contributions={k:float(np.mean([r[k]['mean_wsr_bit_s_hz'] for r in rows])) for k in ('signal','interference')}
        np.testing.assert_allclose(sum(contributions.values()),diff['difference'],atol=1e-12)
        result[name]=dict(frames=int(sel.sum()),routes=len(rows[0]['model']['route_wsr']),maps=len(maps),paired=diff,
                          contributions=contributions,seed_rows=rows,mean_observed_direction_correlation=float(rho[sel].mean()),
                          mean_next_direction_correlation_postscore=float(reference[sel].mean()))
        c=result[name];lo,hi=diff['ci95']
        lines.append(f"| {name} | {c['frames']} / {c['routes']} / {c['maps']} | {diff['model']:.4f} | {diff['baseline']:.4f} | {diff['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {contributions['signal']:+.4f} | {contributions['interference']:+.4f} |")
    lines+=['',f'训练图方向相关度四分位阈值为 {threshold[0]:.5f}、{threshold[1]:.5f}、{threshold[2]:.5f}。分组均把组内非空路线先平均再对地图等权，分组区间为描述性区间。发射帧真实 CSI 只用于计算上述速率和事后方向相关度。', '',f'本次模型为 `{candidate}`，同历史强对照为 `{control}`。','', '[逐图逐种子数据、相关度和物理波束哈希](paired.json)']
    folder=OUT/report;folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'paired.json',dict(candidate=candidate,control=control,candidate_field=candidate_field,control_field=control_field,threshold=threshold.tolist(),scores=result,sources=files))
    (folder/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print(lines[4:10],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--candidate',default='beam-blend/seed-{s}/learned-polished.npz')
    cli.add_argument('--control',default='beam-blend/seed-{s}/matched-wmmse.npz')
    cli.add_argument('--candidate-field');cli.add_argument('--control-field')
    cli.add_argument('--report',choices=('attribution','attribution-propagator','attribution-original'),default='attribution')
    args=cli.parse_args();run(args.candidate,args.control,args.candidate_field,args.control_field,args.report)
