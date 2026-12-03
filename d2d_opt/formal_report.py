"""Generate a read-only confirmation report from the sealed test result, with no model selection."""
import json
import numpy as np
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.statistics import paired_maps
from .dev_review import OUT

def load(p):return json.loads(p.read_bytes())
def interval(p):return f"[{p[0]:.3f}, {p[1]:.3f}]"
def render(result,lock,latency):
    roles=result['methods'];p=result['paired'];parts=lock['spec'];k=parts['method']['k']
    dev=lock['development_paired']; maps=sorted(result['strata'])
    mp=lambda key,t:roles[key][t]['map_wsr']
    computed=paired_maps([mp(str(s),'updated') for s in range(3)],mp('control','updated'),result['strata'])
    for key in ('model','baseline','difference','gain_pct','ci95','seed_means'):
        np.testing.assert_allclose(computed[key],p[key],rtol=0,atol=1e-12)
    families=list(result['strata'].values())
    assert sorted(families.count(s) for s in set(families))==[6,6]
    assert len(maps)==12 and result['frames']==1428 and result['achieved']==bool(p['gain_pct']>=3 and p['ci95'][0]>0)
    first={key:np.mean([mp(str(s),'first')[key] for s in range(3)]) for key in maps}
    update=paired_maps([mp(str(s),'updated') for s in range(3)],first,result['strata'])
    lines=['# 同步 CSI 下一帧波束预测的正式结果','',
        f'已在开发阶段锁定 K={k}、三个独立检查点、排序器、同历史强 WMMSE、代码及统计方法。正式面板包含两类场景、各六张图，共 1,428 个发送帧。每个发射机使用 0.1 mW，发送帧比最新观测晚 12 ms。','',
        f'**{"达到" if result["achieved"] else "未达到"}预登记冲刺目标。** 模型真实 WSR 为 **{p["model"]:.3f} bit/s/Hz**，同历史强 WMMSE 为 **{p["baseline"]:.3f}**，差值 **{p["difference"]:+.3f}**，相对变化 **{p["gain_pct"]:+.2f}%**。按场景分层、整图重采样的 95% 区间为 **{interval(p["ci95"])} bit/s/Hz**。目标要求相对增益至少 3%，且区间下界严格大于零。','',
        '| 评测面板 | 模型三种子均值 | 同历史强对照 | 相对变化 | 配对差 95% 区间 |',
        '|---|---:|---:|---:|---|',
        f'| 开发，8 张图，624 帧 | {dev["model"]:.3f} | {dev["baseline"]:.3f} | {dev["gain_pct"]:+.2f}% | {interval(dev["ci95"])} |',
        f'| 正式留出，12 张图，1,428 帧 | {p["model"]:.3f} | {p["baseline"]:.3f} | {p["gain_pct"]:+.2f}% | {interval(p["ci95"])} |','',
        '## 正式面板逐种子、逐图结果','',
        '| 场景及地图 | 种子 0 | 种子 1 | 种子 2 | 三种子均值 | WMMSE | 模型减 WMMSE | 模型复用首束 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in sorted(maps,key=lambda n:(result['strata'][n],n)):
        seed=np.array([mp(str(s),'updated')[m] for s in range(3)])
        control=mp('control','updated')[m]
        lines.append(f'| {result["strata"][m]} · {m} | {seed[0]:.3f} | {seed[1]:.3f} | {seed[2]:.3f} | {seed.mean():.3f} | {control:.3f} | {seed.mean()-control:+.3f} | {first[m]:.3f} |')
    seed=p['seed_means']
    lines.append(f'| **全图等权** | {seed[0]:.3f} | {seed[1]:.3f} | {seed[2]:.3f} | {p["model"]:.3f} | {p["baseline"]:.3f} | {p["difference"]:+.3f} | {np.mean(list(first.values())):.3f} |')
    lines+=['','| 登记场景 | 地图数 | 模型 | WMMSE | 配对差 |','|---|---:|---:|---:|---:|']
    for family in sorted(set(result['strata'].values())):
        subset=[m for m in maps if result['strata'][m]==family]
        a=np.mean([mp(str(s),'updated')[m] for m in subset for s in range(3)])
        b=np.mean([mp('control','updated')[m] for m in subset])
        lines.append(f'| {family} | {len(subset)} | {a:.3f} | {b:.3f} | {a-b:+.3f} |')
    lines+=['',f'正式模型逐帧更新相对复用每条路线首束增加 **{update["difference"]:.3f} bit/s/Hz**，配对区间 {interval(update["ci95"])}。强 WMMSE 的首束绝对成绩为 {roles["control"]["first"]["mean_wsr_bit_s_hz"]:.3f}。','',
       '## 机制与时延','',
       '开发数据上，对照只替换四端口的相对方向预测使 WSR 提高约 0.793，幅度修正约为 −0.023。完整 K24 原生模型与同预算恒等骨干求解头相差约 0.001。在真实信道上重放波束才能判断预测改动的收益。正式集只比较锁定的两种方法，开发消融不等同于留出因果效应。','',
       '主结果假设所有方法的波束均在指定帧可用。12 ms 定义最新观测到发送帧之间的信道演化跨度。即使当前硬件计算耗时大于 12 ms，该波束仍用目标帧真实信道评分，所有发送帧计入主指标。以下 batch 1 实测从 CPU 同步 CSI 窗口开始，到物理波束返回 CPU 为止，用于说明当前实现的成本。未来硬件上的实际时延尚无测量。','',
       '| 实现 | 理想或交付波束 WSR | P50 ms | P95 ms | P99 ms | 12 ms 按时率 |',
       '|---|---:|---:|---:|---:|---:|']
    for key,v in latency.items():
        if all(tag in v for tag in ('wsr','p50_ms','p95_ms','p99_ms','by_12ms_fraction')):
            lines.append(f'| {key} | {v["wsr"]:.3f} | {v["p50_ms"]:.2f} | {v["p95_ms"]:.2f} | {v["p99_ms"]:.2f} | {100*v["by_12ms_fraction"]:.2f}% |')
    sidecar=OUT/'learned/final-ranker-backbone-ablation.json'
    if sidecar.exists():
        ab=load(sidecar)['paired_full_minus_identity']
        lines+=['',f'锁定后补做的开发集三种子配对中，保持相同训练数据、排序器和求解规则，最终排序系统完整骨干为 {ab["model"]:.3f}，绕过 14 层预训练骨干为 {ab["baseline"]:.3f}。完整骨干的增量为 {ab["difference"]:+.3f}，95% 区间 {interval(ab["ci95"])}。[逐图和逐种子核验](learned/final-ranker-backbone-ablation.json)']
    bound=OUT/'candidate-ceiling.json'
    if bound.exists():
        b=load(bound)
        lines+=['',f'在开发集上，即使事后知道真实信道，每个种子都能从自己每帧的 84 个候选中选最佳，均分也只到 {b["upper"]["model"]:.3f}。同一开发对照提高 3% 需 {b["target"]:.3f}。改进候选覆盖能突破这一固定列表的上界。[如何分别检验候选方向和排序](NEXT-EXPERIMENT.md)']
    lines+=['','[开发主表、各 K 的历史曲线及训练成本](DEVELOPMENT.md) · [相同训练预算的历史长度配对](history-paired.md) · [失败实验与方法调整](ROUND_LOG.md) · [训练与评分复算命令](../../docs/optimization-v2.md) · [冻结登记](confirmation/lock.json) · [逐图原始统计与文件哈希](confirmation/result.json) · [独立物理评分审计](formal-statistics-audit.md) · [实际交付测量](delivery/README.md)','',
        '## 复算','',
        '下列命令会验证已完成的同一份正式结果，并重新生成本表。新的模型设计需要独立的新地图再作确认。','',
        '```powershell',"$py = '.\\.research\\rt-env\\Scripts\\python.exe'",
        f'& $py -m d2d_opt.confirmation evaluate --lock-sha256 {result["lock_sha256"]} --execute-registered-holdout',
        '& $py -m d2d_opt.archive_dev --verify','& $py -m d2d_opt.formal_report','```']
    return '\n'.join(lines)+'\n'
def main():
    f=OUT/'confirmation/result.json';l=OUT/'confirmation/lock.json'
    if not f.is_file() or not l.is_file(): raise SystemExit('A completed, locked confirmation is required')
    result=load(f);lock=load(l)
    if file_digest(l)!=result['lock_sha256']:raise ValueError('Wrong formal result')
    text=render(result,lock,load(OUT/'delivery/latency-tables.json'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=result['paired']; family=result['strata']
    keys=sorted(family,key=lambda k:(family[k],k))
    palette=dict(zip(sorted(set(family.values())),['#285580','#c87932']))
    fig,ax=plt.subplots(figsize=(7.2,5.3),layout='constrained')
    for i,k in enumerate(keys):
        d=p['paired_map_difference'][k]
        ax.hlines(i,min(0,d),max(0,d),color=palette[family[k]],lw=2)
        ax.scatter(d,i,color=palette[family[k]],s=31)
    mean=p['difference'];ci=p['ci95']; y=len(keys)+.7
    ax.errorbar(mean,y,xerr=np.array([[mean-ci[0]],[ci[1]-mean]]),fmt='D',capsize=4,color='#222222')
    ax.set_yticks([*range(len(keys)),y],labels=[*(k+'   '+family[k] for k in keys),'Mean and 95% interval'])
    ax.axvline(0,color='#666666',lw=1);ax.grid(axis='x',alpha=.2);ax.invert_yaxis()
    ax.set_xlabel('Model minus same-history WMMSE (bit/s/Hz)')
    fig.savefig(OUT/'confirmation-map-differences.png',dpi=150);plt.close(fig)
    text=text.replace('## 机制与时延','![正式留出逐图差与分层区间](confirmation-map-differences.png)\n\n## 机制与时延')
    (OUT/'RESULTS.md').write_text(text,encoding='utf-8')
    print(OUT/'RESULTS.md')
if __name__=='__main__':main()
