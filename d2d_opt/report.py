"""Rebuild development tables and figure from the independently verified beam arrays."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from d2d_history.statistics import paired_maps
from d2d_beamforming.simulation import file_digest
from .dev_review import main as verify, OUT

def read(p):return json.loads(p.read_bytes())
def ci(v):return f"[{v[0]:.3f}, {v[1]:.3f}]"
def render():
    lock=OUT/'confirmation/lock.json'
    if lock.exists():
        expected=read(lock)['selection_table_sha256']
        if file_digest(OUT/'dev-review.json')!=expected:
            raise ValueError('Frozen development selection table changed')
    else:verify()
    d=read(OUT/'dev-review.json'); groups=d['groups'];controls=d['controls'];best=d['best_control']
    confirmed={n:g for n,g in groups.items() if set(g['seeds'])=={'0','1','2'} and g['arguments'].get('context')=='lfm'}
    name,g=max(confirmed.items(),key=lambda item:item[1]['comparison']['model'])
    k=g['k']; ctl=controls[str(k)][best[str(k)]]; comp=g['comparison']
    lines=['# 同步 CSI 波束预测开发记录','',
        '本次比较使用 mobile-d2d-sync-variable-history-v1 的 8 张开发图、16 条路线和 624 个共同发送帧。下列分数均为理想交付真实 WSR，单位 bit/s/Hz。每个 Tx 的功率为 0.1 mW，最新 CSI 到发送帧的跨度为 12 ms。开发图来自随机建筑生成器。所有开发区间是选择后的描述性区间。','',
        '## 完整三种子候选','',
        f'按跨种子开发均值排序，当前最高的已完成配置为 `{name}`，K={k}。均值 **{comp["model"]:.3f}**，同 K 已独立复算的最强因果 WMMSE 为 **{comp["baseline"]:.3f}**，相差 **{comp["difference"]:+.3f}（{comp["gain_pct"]:+.2f}%）**。逐图配对差的 95% 区间为 **{ci(comp["ci95"])}**。该行的 3% 目标为 {1.03*comp["baseline"]:.3f}。','',
        '| 候选 | K | 三个种子 | 平均 WSR | 复用首束 | 对同 K 强对照 | 95% 区间 |',
        '|---|---:|---|---:|---:|---:|---|']
    for n,q in sorted(confirmed.items(),key=lambda p:-p[1]['comparison']['model']):
        s=q['comparison']; lst=q['seeds']
        vals=' / '.join(f"{lst[str(i)]['wsr']:.3f}" for i in (0,1,2))
        first=np.mean([v['first']['mean_wsr_bit_s_hz'] for v in lst.values()])
        lines.append(f'| {n} | {q["k"]} | {vals} | {s["model"]:.3f} | {first:.3f} | {s["gain_pct"]:+.2f}% | {ci(s["ci95"])} |')
    lines+=['','## 历史长度与逐帧更新','','下表的模型列固定为 512 次 AdamW 更新、每步 8 帧、冻结骨干、相同矩求解规则和种子 0，以保证不同 K 的比较口径相同。各 K 的对照独立选择预测器和求解方法。','',
        '| K | 同预算模型种子 0 | 强因果 WMMSE | 对照复用首束 | 对照逐帧更新增益 |','|---:|---:|---:|---:|---:|']
    ks=[1,4,8,16,24]; scores=[];base=[];native={}
    for j in ks:
        gn='hidden-fb-risk-t512' if j==8 else f'hidden-length-t512-k{j}'
        c=controls[str(j)][best[str(j)]]; ss=groups.get(gn,{}).get('seeds',{}).get('0',{})
        val=ss.get('wsr',np.nan);scores.append(val);base.append(c['wsr']);native[j]=ss
        first=c['first']['mean_wsr_bit_s_hz']
        lines.append(f'| {j} | {val:.3f} | {c["wsr"]:.3f} | {first:.3f} | {c["wsr"]-first:+.3f} |')
    lines+=['','| 对照历史长度变化 | 强对照的真实 WSR 差 | 逐图 95% 区间 |','|---|---:|---|']
    for before,after in zip(ks,ks[1:]):
        a=controls[str(after)][best[str(after)]];b=controls[str(before)][best[str(before)]]
        paired=paired_maps([a['maps']],b['maps'])
        lines.append(f'| {before} → {after} | {paired["difference"]:+.3f} | {ci(paired["ci95"])} |')
    empirical=OUT/'empirical-risk-k24/dev-scale1-n64-steps64/summary.json'
    if empirical.exists():
        q=read(empirical)['methods']
        curve='、'.join(f'{q[str(i)]["mean_wsr_bit_s_hz"]:.3f}' for i in (0,4,16,64))
        lines+=['',f'在相同的 624 帧、64 个经验后验样本和同一组热启动上，将 K24 对照的经验 WMMSE 更新设为 0、4、16、64 步，真实 WSR 依次为 {curve}。这条曲线说明固定预算下的改进幅度。它不能证明全局最优。[逐预算归档](empirical-risk-k24/dev-scale1-n64-steps64/summary.json)']
    lines+=['','![各历史长度的开发曲线](history-development.png)','','## 逐图结果','',
        '| 开发图 | 所选配置三种子均值 | 同 K 强对照 | 配对差 |','|---:|---:|---:|---:|']
    for m,x in ctl['maps'].items():
        y=np.mean([s['maps'][m] for s in g['seeds'].values()])
        lines.append(f'| {m} | {y:.3f} | {x:.3f} | {y-x:+.3f} |')
    lines+=['','## 差距与消融','',
        '固定两种因果策略的波束，在真实信道上对有用信号功率和干扰加噪声功率做两种替换顺序的平均。旧模型 26.613 到八帧回测误差校准 WMMSE 41.547 的增量中，有用信号贡献 2.252，干扰项贡献 12.682。后者占 84.9%。这个分解描述两套已选波束的速率差。它不能单独证明某个网络模块的因果效应。','',
        '加入前后向时间拟合、对过去一步做回测、再学习过去误差对四端口下一步变化的线性修正，可以单独提升同预算 WMMSE。K8 四端口修正带来的 +0.789 中，方向项为 +0.793 [0.518, 1.086]，行幅度为 −0.023，公共相位的有限抽样差为 −0.001，不确定性重标定为 +0.019。每个链路乘一个公共单位相位不会改变固定波束的真实接收功率。[复算分解](prediction/k8-residual-transfer/ablation.json)','','K8 到 K16 的常规起点预测型 WMMSE 提升 0.777，其中 0.741 落在事后按能量加权的干扰方向变化最大的四分之一接收机帧。分档只用于解释，不作为输入。保持多尺度预测器类别一致时，K8 到 K16 为 +1.644 [0.967, 2.364]，K16 到 K24 为 +0.104 [−0.093, 0.348]。','',
        '| 配对干预 | 已完成配对种子 | WSR 差 | 逐图 95% 区间 |','|---|---:|---:|---|']
    def compare(label,after,before):
        a=groups.get(after,{}).get('seeds',{});b=groups.get(before,{}).get('seeds',{})
        seeds=sorted(set(a)&set(b))
        if not seeds:return
        bs={m:float(np.mean([b[i]['maps'][m] for i in seeds])) for m in b[seeds[0]]['maps']}
        p=paired_maps([a[i]['maps'] for i in seeds],bs)
        lines.append(f'| {label} | {", ".join(seeds)} | {p["difference"]:+.3f} | {ci(p["ci95"])} |')
    compare('8 帧相对 1 帧，固定联合求解方法','hidden-fb-risk-t512','hidden-length-t512-k1')
    compare('完整骨干相对恒等映射，任务模块均训练','hidden-fb-risk-t512','hidden-identity-t512')
    compare('LoRA 相对冻结骨干','hidden-lora-t512','hidden-fb-risk-t512')
    compare('加入投影监督','hidden-projection-t512','hidden-fb-risk-t512')
    for n in groups:
        if n.startswith('hidden-rate-transfer-') and n.endswith('-ranked'):
            compare('训练速率排序相对条件均值排序，'+n.split('transfer-')[-1].split('-ranked')[0],n,n.replace('-ranked','-conditional'))
    compare('多后验排序，完整骨干相对恒等映射','hidden-rate-transfer-n32-s12-multiple-ranked',
            'hidden-rate-transfer-hidden-identity-t512-n32-s12-multiple-ranked')
    compare('最终 K24 原生求解头，完整骨干相对恒等映射','hidden-multiscale-implicit-t1024-k24',
            'hidden-multiscale-implicit-identity-t1024-k24')
    sidecar=OUT/'learned/final-ranker-backbone-ablation.json'
    if sidecar.exists():
        p=read(sidecar)['paired_full_minus_identity']
        lines.append(f'| 最终 K24 排序系统，完整骨干相对恒等映射 | 0, 1, 2 | {p["difference"]:+.3f} | {ci(p["ci95"])} |')
        lines += ['','该项为锁定后的开发集消融。两组独立拟合任务模块，训练帧、排序器权重及选束规则按种子匹配。[逐种子、逐图原始结果](learned/final-ranker-backbone-ablation.json)']
    nonlinear=OUT/'learned-posterior/three-seed.md'
    if nonlinear.exists():
        lines+=['','### 独立的学习后验对照','',
          '8 帧历史下，29,800 参数的相位等变方向网络独立训练三个种子，随后使用经验误差保护 WMMSE，均值 43.736。保留原始线性后验的误差表时为 43.734。相比线性后验 43.384，后者增加 0.350。三个种子使用相同训练预算。这项收益属于小网络的方向预测。[该对照的逐种子结果与命令](learned-posterior/three-seed.md)']
    lines+=['','## Batch 1 实测','','RTX 5070 Ti。计时包括从 CPU 历史窗口到 CPU 取得物理波束。12 ms 按时率单列。','',
        '| 方法及实现 | WSR | P50 ms | P95 ms | P99 ms | 按时 |','|---|---:|---:|---:|---:|---:|']
    latency=OUT/'delivery/latency-tables.json'
    if latency.exists():
        for label,v in read(latency).items():
            if all(key in v for key in ('wsr','p50_ms','p95_ms','p99_ms','by_12ms_fraction')):
                lines.append(f'| {label} | {v["wsr"]:.3f} | {v["p50_ms"]:.2f} | {v["p95_ms"]:.2f} | {v["p99_ms"]:.2f} | {100*v["by_12ms_fraction"]:.1f}% |')
    lines+=['','候选模型与解析对照的计时分别归档。切换 GPU 内核、样本数、起点数或迭代数的结果应使用实际交付的波束重新评分。','',
       '## 训练成本与原始记录','','每次独立训练从预训练骨干和新任务模块启动。下表给出原生神经求解头实验的实际数据覆盖与墙钟时间。并行工作期间测得的墙钟值受设备负载影响。学习曲线、配置和检查点保存在各个种子目录。','',
       '| 实验 | 种子 | 不同训练帧 | 采样次数 | 训练秒 |','|---|---:|---:|---:|---:|']
    for p in sorted((OUT/'learned').glob('*/seed-*/metrics.json')):
        s=read(p);lines.append(f'| {p.parent.parent.name} | {s["seed"]} | {s["unique_train_frames"]} | {s["train_draws"]} | {s["train_seconds"]:.2f} |')
    lines+=['','[逐帧文件清单、校验和及逐种子逐图分数](dev-review.json) · [各历史长度的常规起点 WMMSE](prediction/history.md) · [按四端口变化分组的收益](prediction/direction-change-regimes.json) · [解析 GPU 内核审计](delivery/solver/kernel-audit.json) · [全流程复算](../../docs/optimization-v2.md) · [每轮实验及停止判断](ROUND_LOG.md)','',
       '## 复算','','在项目根目录运行下列 PowerShell 命令。原始数据目录由 .research/data-root.txt 指向 F 盘。报告重建只使用开发地图。','',
       '```powershell',"$py = '.\\.research\\rt-env\\Scripts\\python.exe'","$env:OPENBLAS_NUM_THREADS = '1'",
       '& $py -m d2d_beamforming sync-audit','& $py -m unittest tests.test_optimization_v2 tests.test_variable_sync_csi tests.test_history_study',
       '& $py -m d2d_opt.report','```','','此文件只汇总开发产物。正式同步留出检验单独锁定并归档。完成后见同目录的 RESULTS.md。']
    (OUT/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained');ax.plot(ks,base,'o-',label='Strong same-history WMMSE');ax.plot(ks,scores,'s--',label='Frozen 230M, seed 0, matched training')
    ax.set_xticks(ks);ax.set_xlabel('Causal CSI snapshots');ax.set_ylabel('True WSR (bit/s/Hz)');ax.grid(alpha=.22);ax.legend();fig.savefig(OUT/'history-development.png',dpi=150);plt.close(fig)
    print('Development report:',OUT/'DEVELOPMENT.md')

if __name__=='__main__':render()
