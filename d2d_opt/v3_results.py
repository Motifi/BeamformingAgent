"""Publish the development-stage overview from verified per-map physical results."""
import numpy as np
from d2d_history.statistics import paired_maps
from .v3_report import OUT,read,mean_map,interval


def main():
    summary=read(OUT/'comparison.json');name=summary['winner'];base=summary['strongest_control']
    p=summary['comparisons'][name];score=summary['comparisons'];physical=summary['physical']
    first=paired_maps([s['updated']['map_wsr'] for s in physical],mean_map([s['first'] for s in physical]))
    target=p['baseline']*1.03;signs=sum(v>0 for v in p['paired_map_difference'].values())
    pure=max((n for n in summary['controls'] if '共享模型' not in n),key=lambda n:np.mean(list(mean_map(summary['controls'][n]).values())))
    pure_diff=paired_maps([s['updated']['map_wsr'] for s in physical],mean_map(summary['controls'][pure]))
    attr=read(OUT/'attribution/paired.json')['scores']['all'];con=attr['contributions'];np.testing.assert_allclose(attr['paired']['difference'],p['difference'],atol=1e-10)
    ceiling=lambda k:np.mean(list(mean_map(summary['ceilings'][k]).values()))
    info=read(OUT/'oracle-components/paired.json')['paired'];k=read(OUT/'history-regimes.json')['scores']
    lines=['# 完整复数 CSI 历史的下一帧波束预测','','**本轮在开发集得到微小的平均优势。与共享起点的高预算 WMMSE 相比，逐地图区间跨零，未达到预登记的 3% 目标。本轮新留出地图继续封存。**','',
        '最新观测为发送前 12 ms 的 `H[f−1]`。每个模型只使用当时已获得的 24 帧完整复数 CSI 和登记系统量，输出 8 个发射机各 4 端口的物理波束，每个发射机 0.1 mW。全部 624 个开发发送帧按理想交付计分。先平均路线内各帧，再平均图内路线，然后对 8 张地图等权平均。', '',
        '数值接口的两项诊断分别为上一帧直接求解 25.784637 和发送帧真实 CSI 离线求解 47.830518 bit/s/Hz。本轮强因果 WMMSE 可利用完整历史预测下一帧。[624 帧数值诊断](../history-v1/REPORT.md)','',
        '| 开发集比较 | 模型 | WMMSE | 模型差 | 相对增幅 | 逐图配对 95% 区间 |','|---|---:|---:|---:|---:|---|',
        f'| 双方共享模型给出的起点和可行候选 | {p["model"]:.4f} | {p["baseline"]:.4f} | {p["difference"]:+.4f} | {p["gain_pct"]:+.3f}% | {interval(p["ci95"])} |',
        f'| 独立生成起点的最强已测 WMMSE | {pure_diff["model"]:.4f} | {pure_diff["baseline"]:.4f} | {pure_diff["difference"]:+.4f} | {pure_diff["gain_pct"]:+.3f}% | {interval(pure_diff["ci95"])} |','',
        f'主模型为「{name}」，强对照为「{base}」。独立起点对照为「{pure}」。模型三个种子分别得到 '+ '、'.join(f'{s:.4f}' for s in p['seed_means'])+f'。逐图先平均种子，{signs}/8 张图的模型差为正。区间为开发选择后的整图配对重采样结果。上表两行使用同一批模型波束。[逐图逐种子主表](DEVELOPMENT.md) · [逐帧复核](comparison.json)','',
        '## 收益来自哪里','',
        f'在相同 113 束中，模型用经训练校准的效用与后验条件期望的等权平均选择最终束。对照以完整候选及 4 个共享起点为基础，再按同一 64 样本后验的经验 WSR 选择。把两个实际输出的信号和干扰功率分开归因，信号项贡献 {con["signal"]:+.4f}，干扰项贡献 {con["interference"]:+.4f} bit/s/Hz，两者之和为 {p["difference"]:+.4f}。[逐图与高相关窗口分解](attribution/README.md)', '',
        f'在固定 196 个候选的独立诊断中，只替换下一帧干扰行的四端口真实方向，所选束的真实 WSR 增加 {info["oracle-cross-directions"]["difference"]:.4f}。只替换所有链路的幅度增加 {info["oracle-all-gains"]["difference"]:.4f}。真实值仅在此事后干预中使用，因果预测能恢复其中多少仍须实测。[方向与幅度替换](oracle-components/README.md)', '',
        f'同一方法复用各路线首束的绝对分数为 {first["baseline"]:.3f}，逐帧更新增加 {first["difference"]:.3f}，95% 区间 {interval(first["ci95"])}。在早一轮按各 K 调优的强 WMMSE 实验中，K=1、4、8、16、24 的分数依次为 '+ '、'.join(f'{k[str(h)]["all"]["mean_wsr_bit_s_hz"]:.3f}' for h in (1,4,8,16,24))+'。这些数字说明已有预测器的历史收益；本轮最高组合的完整结构只在 K=24 研究。[历史长度与高相关子集](history-regimes.md) · [等预算冻结骨干曲线](../optimization-v2/DEVELOPMENT.md#历史长度与逐帧更新)','']
    pair=summary['ablations'].get('双起点协调 learned-polished vs 整套恒等编码 双起点精修')
    if pair:
        lines += [f'在同一 K、训练预算与最终求解规则下，用完整预训练骨干替换恒等映射的配对差为 {pair["difference"]:+.4f}，95% 区间 {interval(pair["ci95"])}。两组独立训练任务参数并重建整个模型端点。[骨干消融](DEVELOPMENT.md#固定候选评分或输入后的配对消融)','']
    lines+=['## 候选上限与路线判断','',
        f'按最强同信息对照，当前 3% 门槛是 **{target:.4f}**。最终 113 束即使每帧事后选到最好也只有 **{ceiling("双起点间搜索与精修"):.4f}**。另一套双轴传播器的 402 束事后上限为 **{ceiling("双轴传播器情景 all-upper"):.4f}**。每个上限只约束对应的固定候选集合。扩展原情景的候选评分，从短名单改为对 402 束全部评分，也没有提高整体真实 WSR。[分轮假设、训练成本和负结果](ROUND_LOG.md) · [双轴传播实验](propagator/README.md)', '',
        '上一轮已锁定的独立 12 图、1,428 帧正式实验得到 49.312 对 49.193，+0.24%，整图配对差的 95% 区间为 [−0.074, +0.316]。修改后的模型没有在该队列重新调试或检验。新的独立 12 图已预登记并封存。[上一轮正式结果](../optimization-v2/RESULTS.md) · [新地图登记](independent-maps.md)', '',
        '## 复算与实际交付','','开发选择按理想交付的全帧真实 WSR。实测 batch 1 交付从 CPU 上的原始复数历史开始，至 CPU 取得物理波束结束，硬件与运行时负载单列。', '',
        '[数据、训练及复算命令](../../docs/optimization-v3.md) · [图示](direction-and-policy.png) · [逐地图与逐种子结果](comparison.json)']
    audit=OUT/'decision-audit.md'
    if audit.is_file():
        review=read(OUT/'decision-audit.json')
        if 'offline_pool_unions' in review:
            union=review['offline_pool_unions']['all_three']['paired_vs_shared_control']
            insertion=next(i for i,line in enumerate(lines) if line.startswith('上一轮已锁定的独立'))
            lines[insertion:insertion]=[f'独立复核将最终 113 束、原情景 402 束和双轴传播器的 402 束按相同种子与发送帧合并，再用真实 CSI 逐帧挑出最佳，得到 **{union["model"]:.4f}**。它比共享起点 WMMSE 的 3% 门槛低 **{target-union["model"]:.4f}**。这是对这批开发帧和现有三组候选的直接检查。要检验更大的增益，需要能生成三组候选以外的有效波束。[逐帧并集审阅](decision-audit.md)','']
        lines+=['','[最终候选、同起点控制与纯信道预测控制的独立审阅](decision-audit.md)']
    for path in ('runtime/README.md','runtime/RESULTS.md','runtime/blend/README.md'):
        if (OUT/path).is_file():lines+=['',f'[原始窗口端到端时延实测]({path})'];break
    folder=OUT/'runtime/beam-blend'
    if all((folder/f'seed-{s}/timing.json').is_file() for s in range(3)):
        lines+=['','| 最终策略的独立热请求 | 样本数 | P50 ms | P95 ms | P99 ms | 12 ms 按时 |','|---|---:|---:|---:|---:|---:|']
        for method,label in [('learned-polished','模型'),('matched-wmmse','共享起点与候选的 WMMSE')]:
            times=[]
            for s in range(3):
                with np.load(folder/f'seed-{s}/{method}-timing.npz') as z:times.extend(z['latency_ms'])
            p50,p95,p99=np.percentile(times,[50,95,99]);ontime=int(np.count_nonzero(np.asarray(times)<=12.))
            lines.append(f'| {label} | {len(times)} | {p50:,.0f} | {p95:,.0f} | {p99:,.0f} | {ontime}/{len(times)} |')
        lines+=['','Intel i5-13600KF、RTX 5070 Ti；计时期间有其他研发进程。三个种子各 8 次、覆盖八张开发地图、固定发送帧 44。P99 受有限采样影响，理想交付 WSR 使用全部 624 帧。']
    if all((folder/f'seed-{s}/raw-batch-replay.json').is_file() for s in range(3)):
        checks=[read(folder/f'seed-{s}/raw-batch-replay.json')['results'] for s in range(3)]
        if not all(method['exact_physical_decisions']==method['calls']==12 and method['max_abs_wsr_error']==0 for per_seed in checks for method in per_seed.values()):
            raise ValueError('Raw final policy replay failed')
        lines+=['','最终模型和匹配 WMMSE 各从原始窗口重放 36 个种子–帧组合（三种子各 12 帧），两者的波束与物理 WSR 均逐位复现。另在种子 0 的实际推理入口替换或截断目标帧及之后的 CSI，模型及对照的物理波束均逐位相同。[原始重放汇总](runtime/beam-blend/summary.json) · [未来隔离收据](runtime/beam-blend/seed-0/future-isolation.json)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()
