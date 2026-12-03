"""Audit the registered equal-frame K sweep within high-correlation observations."""
import numpy as np
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .v3_attribution import cross_direction_correlation
from .v3_report import OLD,OUT,read


def main():
    review=read(OLD/'dev-review.json');dev=load_routes('dev')
    ids=np.array([(r.map_id,r.route_id,f) for r in dev for f in r.frames]);assert len(ids)==624
    rho=np.concatenate([cross_direction_correlation(r.h[r.frames-2],r.h[r.frames-1]) for r in dev])
    cuts={'all':np.ones(len(rho),bool),'rho>=0.95':rho>=.95,'rho>=0.99':rho>=.99}
    scores={};files={}
    for k in (1,4,8,16,24):
        selected=review['controls'][str(k)][review['best_control'][str(k)]]
        path=ROOT/selected['beam_file'];files[k]=file_digest(path)
        if files[k]!=selected['file_sha256']:raise ValueError('Registered control beam changed')
        with np.load(path) as z:
            np.testing.assert_array_equal(ids,np.stack([z[name] for name in ('map_id','route','frame')],axis=-1));beams=z['beam']
        offset=0;physical=[]
        for r in dev:
            sl=slice(offset,offset+len(r.frames));offset=sl.stop
            physical.extend(score_physical(r.h[r.frames],beams[sl],r.weights,r.noise_w)[1])
        scores[k]={g:aggregate(*ids[use,:2].T,np.array(physical)[use]) for g,use in cuts.items()}
        np.testing.assert_allclose(scores[k]['all']['mean_wsr_bit_s_hz'],selected['wsr'],atol=1e-9,rtol=0)
    lines=['# 高相关观测中的历史长度收益','','复算上一轮已登记、按各自历史长度选定的 WMMSE。全部波束按本轮原始物理行信道重新评分。这里的变化同时包含历史长度及其匹配预测器的选择。独立训练的同预算骨干曲线见[原历史长度实验](../optimization-v2/DEVELOPMENT.md#历史长度与逐帧更新)。','',
           '| 输入分组 | 帧 / 路线 / 地图 | K=1 | K=4 | K=8 | K=16 | K=24 | K24 相对 K16 差 [整图 95%] |','|---|---|---:|---:|---:|---:|---:|---|']
    intervals={}
    for group,use in cuts.items():
        p=paired_maps([scores[24][group]['map_wsr']],scores[16][group]['map_wsr']);intervals[group]=p
        s=scores[24][group];digits=' | '.join(f'{scores[k][group]["mean_wsr_bit_s_hz"]:.3f}' for k in (1,4,8,16,24))
        lines.append(f'| {group} | {use.sum()} / {len(s["route_wsr"])} / {len(s["map_wsr"])} | {digits} | {p["difference"]:+.3f} [{p["ci95"][0]:+.3f}, {p["ci95"][1]:+.3f}] |')
    lines+=['','相关度为发送前最后两帧干扰行方向的平方余弦，按最新交叉链路功率加权。相关度至少 0.99 的子集只覆盖三张开发地图。该历史曲线的求解预算早于本轮 24 帧双轴传播器，无法据此单独确定新算法的最优 K。','', '[逐图与原波束哈希](history-regimes.json)']
    write_json(OUT/'history-regimes.json',dict(frames=len(ids),scores=scores,paired=intervals,registered_beam_sha256=files))
    (OUT/'history-regimes.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(lines[-6:-3],flush=True)


if __name__=='__main__':main()
