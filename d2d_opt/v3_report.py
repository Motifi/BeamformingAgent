"""Summarize three matched seeds and verify physical WSR on the registered development frame keys."""
from pathlib import Path
import json
import numpy as np
from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps


OUT=ROOT/'results/optimization-v3'
OLD=OUT.parent/'optimization-v2'
SEEDS=(0,1,2)


def read(path):
    return json.loads(path.read_bytes())


def mean_map(rows):
    keys=rows[0]['map_wsr']
    if len(keys)!=8 or any(set(keys)!=set(r['map_wsr']) for r in rows):
        raise ValueError('Expected the same eight development maps')
    return {k:float(np.mean([r['map_wsr'][k] for r in rows])) for k in keys}


def interval(ci):
    return f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'


def collect():
    groups={'model':{},'control':{},'upper':{}}
    receipts={};beams={}
    def expand(path,s):return OUT/path.format(s=s,branch='' if s==0 else f'seed-{s}/')
    def add(group,name,path,fields,physical=None,payload=None):
        paths=[expand(path,s) for s in SEEDS]
        if not all(p.exists() for p in paths):return
        records=[]
        for p in paths:
            entry=read(p)
            for k in fields:entry=entry[k]
            if len(entry['map_wsr'])!=8 or len(entry['route_wsr'])!=16:raise ValueError(name)
            records.append(entry)
        groups[group][name]=records
        receipts[group+'/'+name]=[dict(path=p.relative_to(ROOT).as_posix(),sha256=file_digest(p)) for p in paths]
        if physical:beams[name]=[(expand(physical,s),payload) for s in SEEDS]
    for tag in ('gaussian320','empirical64','empirical128'):
        add('control','联合创新 '+tag,'directions/seed-{s}/strong-control.json',['scores',tag,'score'])
        add('control','多普勒 '+tag,'doppler/seed-{s}/all-wmmse.json',['scores',tag,'score'])
        for mode in ('blended','mixture'):
            add('control',mode+' '+tag,'mixed-control/seed-{s}/'+mode+'.json',['rows',tag])
    for tag in ('gaussian320','empirical64','empirical128','empirical256_continuation'):
        add('control','窗口误差校准 '+tag,'local-risk/seed-{s}/strong-control.json',['scores',tag])
    for tag in ('gaussian320','empirical64','empirical128','empirical256'):
        add('control','融合多普勒与局部风险 '+tag,'doppler/scenario-control/seed-{s}/summary.json',['scores',tag])
    for mode in ('winner','all7'):
        for length in ('512','1024'):
            add('control','融合后验 '+mode+' '+length,'doppler/scenario-control/extended/seed-{s}/'+mode+'.json',['scores',length])
    for length in ('2048','4096'):
        add('control','融合后验 winner '+length,'doppler/scenario-control/extended/single-tail/seed-{s}/winner-'+length+'.json',['score'])
    for length in ('1024','2048','4096'):
        paths=[OUT/f'propagator/long/seed-{s}/summary.json' for s in SEEDS]
        if all(p.is_file() and length in read(p).get('scores',{}) for p in paths):
            add('control','双轴传播器 winner '+length,'propagator/long/seed-{s}/summary.json',['scores',length])
    add('model','联合创新 76 束','directions/seed-{s}/development.json',['scores','union_combined'])
    add('upper','联合创新 76 束','directions/seed-{s}/development.json',['scores','union_hindsight'])
    def arm(kind,name,folder,table,tag,filename='summary.json'):
        add(kind,name,folder+'/'+filename,[table,tag],folder+'/'+tag+'.npz' if kind=='model' else None)
    arm('model','空间模式 126 束','spatial-modes/seed-{s}','scores','expanded_mixture')
    arm('upper','空间模式 126 束','spatial-modes/seed-{s}','scores','union_upper')
    add('model','76 束投影校准','projection/s8-t512/seed-{s}/dev-direction/summary.json',['methods','mixture-0.25','score'],
        'projection/s8-t512/seed-{s}/dev-direction/mixture-0.25.npz')
    add('model','76 束匹配训练校准','joint-calibration/s8-t512/seed-{s}/dev.json',['rows','0.5'],
        'joint-calibration/s8-t512/seed-{s}/dev-0.5.npz')
    arm('model','196 束学习排序','mixed-solver/seed-{s}','rows','mixed_rank')
    arm('model','196 束条件期望排序','mixed-solver/seed-{s}','rows','ensemble')
    arm('upper','融合空间模式与联合方向 196 束','mixed-solver/seed-{s}','rows','expanded_upper')
    for fraction in ('0','0.25','0.5','1'):
        for variant in ('fixed','expanded'):
            tag=variant+'-'+fraction
            arm('model','逐发射机搜索 '+tag,'coordinate-field/seed-{s}','rows',tag)
    arm('upper','逐发射机搜索','coordinate-field/seed-{s}','rows','expanded-upper')
    for tag in ('ranked','calibration','mixed','empirical'):
        arm('model','连续修正 '+tag,'continuous/seed-{s}','rows',tag)
    arm('upper','加入连续修正','continuous/seed-{s}','rows','union-upper')
    for tag in ('anchor','mixed','empirical','calibrated'):
        arm('model','联合情景 '+tag,'scenarios/seed-{s}','rows',tag)
    for tag in ('all-upper','shortlist-upper','scenarios-upper'):
        arm('upper','联合情景 '+tag,'scenarios/seed-{s}','rows',tag)
    for tag in ('short-mixed','full-mixed','short-symmetry','full-symmetry'):
        arm('model','全候选排序 '+tag,'full-ranking/seed-{s}','rows',tag)
    for tag in ('coordinate','continuous','mixed'):
        arm('model','整套恒等编码 '+tag,'identity-chain/seed-{s}','rows',tag)
    for tag in ('original','fit'):
        arm('model','按强束干扰拟合 '+tag,'leakage-fit/seed-{s}','rows',tag,'development.json')
    for tag in ('gaussian320','empirical64','empirical128','empirical256'):
        add('control','双轴传播器 '+tag,'propagator/{branch}dev-wmmse.json',['results',tag,'score'])
    for tag in ('mixed','empirical','calibrated'):
        add('model','双轴传播器情景 '+tag,'propagator/{branch}dev-scenarios-corrected.json',['rows',tag,'new'],
            'propagator/{branch}dev-scenarios-corrected.npz',tag)
    for tag in ('all-upper','shortlist-upper'):
        add('upper','双轴传播器情景 '+tag,'propagator/{branch}dev-scenarios-corrected.json',['rows',tag,'new'])
    for tag in ('midpoint','learned','learned-polished'):
        arm('model','双起点协调 '+tag,'beam-blend/seed-{s}','rows',tag)
    arm('control','经验 WMMSE（共享模型与长预算起点）','beam-blend/seed-{s}','rows','matched-wmmse')
    arm('upper','双起点间搜索与精修','beam-blend/seed-{s}','rows','upper')
    arm('model','整套恒等编码 双起点精修','identity-chain/blend/seed-{s}','rows','learned-polished')
    for context in ('frozen','lora','identity'):
        for tag in ('fixed','expanded','new'):
            add('model','独立模式读出 '+context+' '+tag,'backbone-modes/'+context+'-s4-t512/seed-{s}/score.json',['rows',tag],
                'backbone-modes/'+context+'-s4-t512/seed-{s}/dev-'+tag+'.npz')
    for tag in ('fixed-calibrated','mixture'):
        arm('model','空间模式网络 '+tag,'mode-network/s4-t1024/seed-{s}','rows',tag,'dev.json')
    arm('upper','学习空间模式','mode-network/s4-t1024/seed-{s}','rows','upper','dev.json')
    old=read(OLD/'dev-review.json')
    base=old['controls']['24'][old['best_control']['24']]
    groups['control']['上一轮强因果 WMMSE']=[dict(map_wsr=base['maps'],route_wsr=base['routes'],mean_wsr_bit_s_hz=base['wsr'])]*3
    choice=read(OLD/'confirmation/lock.json')['spec']['candidate']
    previous=old['groups'][choice]['seeds']
    groups['model']['上一轮锁定模型']=[dict(map_wsr=previous[str(s)]['maps'],mean_wsr_bit_s_hz=previous[str(s)]['wsr']) for s in SEEDS]
    beams['上一轮锁定模型']=[(ROOT/previous[str(s)]['beam_file'],None) for s in SEEDS]
    return groups,receipts,beams


def verify_best(paths,reference):
    routes=load_routes('dev')
    keys=np.array([(r.map_id,r.route_id,int(f)) for r in routes for f in r.frames])
    output=[]
    for i,(p,payload) in enumerate(paths):
        with np.load(p,allow_pickle=False) as z:
            saved_keys=z['ids'] if 'ids' in z else np.stack([z['map_id'],z['route'],z['frame']],axis=-1)
            np.testing.assert_array_equal(keys,saved_keys)
            prefix='' if payload is None else payload+'_'
            beams=z[prefix+'beam'];archived=z[prefix+'wsr']
        updated=[];first=[];offset=0
        for r in routes:
            end=offset+len(r.frames);w=beams[offset:end];offset=end
            updated.extend(score_physical(r.h[r.frames],w,r.weights,r.noise_w)[1])
            first.extend(score_physical(r.h[r.frames],np.broadcast_to(w[:1],w.shape),r.weights,r.noise_w)[1])
        np.testing.assert_allclose(archived,updated,atol=3e-6,rtol=2e-7)
        score=aggregate(*keys[:,:2].T,np.asarray(updated))
        np.testing.assert_allclose(score['mean_wsr_bit_s_hz'],reference[i]['mean_wsr_bit_s_hz'],atol=1e-8,rtol=0)
        output.append(dict(updated=score,first=aggregate(*keys[:,:2].T,np.asarray(first)),sha256=file_digest(p)))
    return output


def main():
    groups,files,beams=collect()
    models=groups['model'];controls=groups['control']
    best_control=max(controls,key=lambda k:np.mean(list(mean_map(controls[k]).values())))
    base=mean_map(controls[best_control])
    comparisons={k:paired_maps([r['map_wsr'] for r in rows],base) for k,rows in models.items()}
    eligible=[k for k in comparisons if not k.startswith(('整套恒等编码','独立模式读出 identity'))]
    winner=max(eligible,key=lambda k:comparisons[k]['model'])
    p=comparisons[winner]
    lines=['# 同步 24 帧历史新路线的开发评测','',
           '使用相同的 8 张开发地图、16 条路线、624 个发送帧，每个 Tx 使用 0.1 mW。12 ms 为最新可见 CSI 至发送帧的间隔。所有发送帧按理想交付计分。种子 0、1、2 先在图内平均。文中区间均为开发选择后的整图配对 95% 区间，单位为 bit/s/Hz。','',
           f'完整三种子非恒等主候选中最高的是「{winner}」，平均 **{p["model"]:.4f}**。同口径最高的已完成 WMMSE 为「{best_control}」，平均 **{p["baseline"]:.4f}**，模型相差 **{p["difference"]:+.4f}（{p["gain_pct"]:+.3f}%）**，区间 **{interval(p["ci95"])}**。该开发对照提高 3% 需要 **{1.03*p["baseline"]:.4f}**。','',
           '| 完整三种子候选 | 种子 0 / 1 / 2 | 平均 WSR | 对最强对照 | 配对差 95% 区间 |','|---|---|---:|---:|---|']
    for name,c in sorted(comparisons.items(),key=lambda i:-i[1]['model']):
        vals=' / '.join(f'{v:.3f}' for v in c['seed_means'])
        lines.append(f'| {name} | {vals} | {c["model"]:.3f} | {c["gain_pct"]:+.2f}% | {interval(c["ci95"])} |')
    lines+=['','## 相同信息的 WMMSE 与有限候选集合','',
            '| WMMSE 配置 | 种子 0 / 1 / 2 | 平均 WSR |','|---|---|---:|']
    for name,rows in sorted(controls.items(),key=lambda i:-np.mean(list(mean_map(i[1]).values()))):
        vals=[r['mean_wsr_bit_s_hz'] for r in rows]
        lines.append('| '+name+' | '+' / '.join(f'{v:.3f}' for v in vals)+f' | {np.mean(vals):.3f} |')
    lines+=['','| 固定候选集合 | 事后每帧选最佳的平均 WSR |','|---|---:|']
    for name,rows in groups['upper'].items():
        lines.append(f'| {name} | {np.mean(list(mean_map(rows).values())):.3f} |')
    lines+=['','事后上界只适用于该配置已经生成的物理候选。所有因果决策均在发送帧真实信道进入评分前完成。','',
            '## 当前最高配置逐图与首束','','| 开发地图 | 模型三种子均值 | 同历史强对照 | 配对差 |','|---|---:|---:|---:|']
    maps=mean_map(models[winner])
    for m,val in maps.items():lines.append(f'| {m} | {val:.3f} | {base[m]:.3f} | {val-base[m]:+.3f} |')
    physical={}
    if winner in beams:
        physical=verify_best(beams[winner],models[winner])
        change=paired_maps([r['updated']['map_wsr'] for r in physical],mean_map([r['first'] for r in physical]))
        lines+=['',f'复用各路线首束为 {change["baseline"]:.3f}，逐帧更新增加 {change["difference"]:.3f}，区间 {interval(change["ci95"])}。对三个种子的实际波束已分别用登记接收机权重、噪声和物理行信道重新评分。']
    pairs=[('196 束学习排序','196 束条件期望排序'),('逐发射机搜索 fixed-0.5','196 束学习排序'),
           ('逐发射机搜索 expanded-0.5','逐发射机搜索 fixed-0.5'),('联合情景 mixed','联合情景 anchor'),
           ('全候选排序 full-mixed','全候选排序 short-mixed'),('全候选排序 full-symmetry','全候选排序 full-mixed'),
           ('独立模式读出 frozen fixed','独立模式读出 identity fixed'),('独立模式读出 lora fixed','独立模式读出 frozen fixed'),
           ('联合情景 mixed','整套恒等编码 mixed'),('双起点协调 learned-polished','整套恒等编码 双起点精修'),
           ('双起点协调 learned-polished','联合情景 mixed'),('按强束干扰拟合 fit','按强束干扰拟合 original')]
    ablations={}
    lines+=['','## 固定候选、评分或输入后的配对消融','','| 实验组 | 参照组 | 真实 WSR 差 | 配对差 95% 区间 |','|---|---|---:|---|']
    for a,b in pairs:
        if a in models and b in models:
            c=paired_maps([v['map_wsr'] for v in models[a]],mean_map(models[b]))
            ablations[a+' vs '+b]=c
            lines.append(f'| {a} | {b} | {c["difference"]:+.4f} | {interval(c["ci95"])} |')
    lines+=['','独立模式读出的三组各从同一骨干版本和新任务投影启动，各训练 512 步。`fixed` 行只改变补充信道预测所用的骨干配置，所有组共享同一组 196 个物理候选，以及产生这组候选的原始完整骨干。','',
            '[逐图逐种子数据与输入哈希](comparison.json) · [分轮结果和成本](ROUND_LOG.md) · [复算命令](../../docs/optimization-v3.md) · [高相关窗口的历史曲线](history-regimes.md) · [信号与干扰归因](attribution/README.md) · [融合后验 WMMSE 求解预算](doppler/scenario-control/extended/README.md) · [双轴传播器](propagator/README.md) · [完整训练集直接波束头](beam/reproduce.md) · [幅度与方向的信息价值](oracle-components/README.md) · [新地图封存](independent-maps.md) · [上一轮正式结果](../optimization-v2/RESULTS.md)']
    write_json(OUT/'comparison.json',dict(frames=624,development_only=True,seeds=list(SEEDS),winner=winner,
               strongest_control=best_control,eligible=eligible,comparisons=comparisons,controls=controls,ceilings=groups['upper'],
               physical=physical,ablations=ablations,sources=files))
    (OUT/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(winner,p['model'],best_control,p['baseline'],p['gain_pct'],p['ci95'],flush=True)


if __name__=='__main__':main()
