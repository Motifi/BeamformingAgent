"""Post-scoring interventions on gain and spatial direction for 196 already-fixed beams."""
import json
from time import perf_counter
import numpy as np
from d2d_beamforming.metrics import TX_POWER, score_physical
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import aggregate, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_scenarios import OUT as SOURCE

OUT=SOURCE.parent/'oracle-components'
DIRECT=np.eye(8,dtype=bool)


def utility(p,weights):
    signal=p.diagonal(axis1=-2,axis2=-1)
    interference=np.where(DIRECT,0,p).sum(-1)
    return (np.log1p(signal/(1+interference))*weights/np.log(2)).sum(-1).mean(1)


def intervene(draws,truth,beams,weights):
    samples=np.einsum('bsrtp,bctp->bscrt',draws,beams,optimize=True)
    forecast=abs(samples)**2
    future=abs(np.einsum('brtp,bctp->bcrt',truth,beams,optimize=True))[:,None]**2
    norm=(abs(draws)**2).sum(-1)[:,:,None]
    true_norm=(abs(truth)**2).sum(-1)[:,None,None]
    # When a row is exactly zero its direction is undefined. Keep the available row's direction.
    magnitude=np.where(norm>0,forecast*np.divide(true_norm,norm,out=np.zeros_like(norm),where=norm>0),future)
    direction=np.where(true_norm>0,future*np.divide(norm,true_norm,out=np.zeros_like(norm),where=true_norm>0),forecast)
    interventions={'causal':forecast,'oracle-all-gains':magnitude,'oracle-cross-directions':np.where(DIRECT,forecast,direction),
                   'oracle-direct-directions':np.where(DIRECT,direction,forecast),'oracle-all-directions':direction,
                   'oracle-cross-rows':np.where(DIRECT,forecast,future),'oracle-direct-rows':np.where(DIRECT,future,forecast),
                   'oracle-all-rows':future}
    future_wsr=utility(future,weights)
    return {k:np.take_along_axis(future_wsr,utility(p,weights).argmax(1)[:,None],axis=1)[:,0] for k,p in interventions.items()}


def main():
    started=perf_counter();routes=load_routes('dev');records=[];sources=[]
    for seed in (0,1,2):
        posterior=SOURCE.parent/f'doppler/scenario-control/seed-{seed}/posterior.npz'
        candidates=SOURCE.parent/f'mixed-solver/seed-{seed}/candidates.npz'
        with np.load(posterior,allow_pickle=False) as z: ids=z['ids'];samples=z['samples'][:,1::4]
        with np.load(candidates,allow_pickle=False) as z:
            np.testing.assert_array_equal(ids,z['ids']);beams=z['beam']/np.sqrt(TX_POWER)
        offset=0;rows={}
        for route in routes:
            for fs in np.array_split(route.frames,10):
                sl=slice(offset,offset+len(fs));offset=sl.stop
                np.testing.assert_array_equal(ids[sl],[(route.map_id,route.route_id,f) for f in fs])
                h=route.h[fs].astype(complex)*np.sqrt(TX_POWER/route.noise_w)
                result=intervene(samples[sl],h,beams[sl],route.weights)
                for k,x in result.items():rows.setdefault(k,[]).append(x)
        assert offset==len(ids)==624
        records.append({k:aggregate(*ids[:,:2].T,np.concatenate(v)) for k,v in rows.items()})
        sources.append({p.name:file_digest(p) for p in (posterior,candidates)})
    base={k:np.mean([r['causal']['map_wsr'][k] for r in records]) for k in records[0]['causal']['map_wsr']}
    stats={k:paired_maps([r[k]['map_wsr'] for r in records],base) for k in records[0]}
    # A unit-modulus rotation independently applied to every link preserves its projected power exactly.
    rng=np.random.default_rng(20261203)
    h=routes[0].h[routes[0].frames[:8]].astype(complex)
    w=beams[:8,0]*np.sqrt(TX_POWER)
    rotated=h*np.exp(1j*rng.uniform(-np.pi,np.pi,h.shape[:-1]))[...,None]
    physical=lambda x:score_physical(x,w,routes[0].weights,routes[0].noise_w)[1]
    delta=float(np.abs(physical(h)-physical(rotated)).max());assert delta<1e-9
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'paired.json',dict(frames=624,beams=196,draws=16,seeds=[0,1,2],seconds=perf_counter()-started,
               independent_row_phase_max_difference=delta,seed_rows=records,paired=stats,input_sha256=sources))
    title={'causal':'仅历史预测后验','oracle-all-gains':'所有链路的真实幅度','oracle-cross-directions':'仅干扰链路的真实四端口方向',
           'oracle-direct-directions':'仅直达链路的真实四端口方向','oracle-all-directions':'所有链路的真实四端口方向',
           'oracle-cross-rows':'干扰链路的完整真实信道','oracle-direct-rows':'直达链路的完整真实信道','oracle-all-rows':'完整真实信道'}
    lines=['# 幅度与干扰方向的事后替换实验','','三个种子分别使用其同一组 196 个因果物理候选和 16 个训练创新样本。仅在离线诊断中，将每个样本指定部分的物理量替换成下一帧的真实值，再按相同的条件期望速率从固定候选选束，并在真实信道评分。这量出指定信息对选束的价值，不能解释为这些信息可从过去恢复。公共相位在复数行信道上独立改变时，固定束的投影功率不变。','',
           '| 离线评分所用信息 | 所选束真实 WSR | 相对因果选择的差 | 整图配对 95% 区间 |','|---|---:|---:|---|']
    for k,p in stats.items():lines.append(f'| {title[k]} | {p["model"]:.4f} | {p["difference"]:+.4f} | [{p["ci95"][0]:+.4f}, {p["ci95"][1]:+.4f}] |')
    lines+=['',f'对 8 个固定开发帧各链路独立旋转公共相位，真实 WSR 最大变化为 {delta:.2e} bit/s/Hz。', '', '[逐图、逐种子结果与输入哈希](paired.json)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:round(v['difference'],5) for k,v in stats.items()}),flush=True)


if __name__=='__main__':main()
