"""Quantify the ceiling of the locked candidate list on development data only."""
import json
from pathlib import Path
import numpy as np
from d2d_history.statistics import paired_maps
from d2d_beamforming.simulation import ROOT, file_digest
from .dev_review import OUT


def read(path):
    return json.loads(path.read_bytes())


def run():
    lock = read(OUT/'confirmation/lock.json')
    table = OUT/'dev-review.json'
    if file_digest(table) != lock['selection_table_sha256']:
        raise ValueError('Development selection file differs from the locked table')
    spec = lock['spec']
    if spec['method']['head'] != 'ranked':
        raise ValueError('This analysis requires archived finite candidate lists')
    table = read(table)
    ctl = table['controls'][str(spec['method']['k'])][spec['control_name']]['maps']
    rows = []
    for i in spec['seeds']:
        summary_path = (ROOT/Path(spec['dev_reference'][str(i)]['path'])).with_name('summary.json')
        if file_digest(summary_path) != lock['inputs']['files'][summary_path.relative_to(ROOT).as_posix()]:
            raise ValueError('Changed candidate evaluation')
        row = read(summary_path)
        actual = row['ranked']['map_wsr']
        upper = row['post_scoring_candidate_upper_bound']['map_wsr']
        if set(actual) != set(upper) or any(upper[m] + 1e-8 < actual[m] for m in actual):
            raise ValueError('Inconsistent candidate bound')
        rows.append(row)
    def maps(key):
        return [r[key]['map_wsr'] for r in rows]
    def avg(key):
        return {m:float(np.mean([r[m] for r in maps(key)])) for m in ctl}
    ranked = paired_maps(maps('ranked'), ctl)
    posthoc = paired_maps(maps('post_scoring_candidate_upper_bound'), ctl)
    improvement = paired_maps(maps('ranked'), avg('conditional'))
    remaining = paired_maps(maps('post_scoring_candidate_upper_bound'), avg('ranked'))
    np.testing.assert_allclose(ranked['model'], lock['development_paired']['model'], rtol=0, atol=1e-12)
    target = (1+lock['formal_target']['minimum_gain_pct']/100)*ranked['baseline']
    result = dict(development_only=True, frames=624, seeds=spec['seeds'], scenario='8 development maps',
                  baseline=ranked['baseline'], target=target, ranked=ranked, upper=posthoc,
                  learned_minus_conditional=improvement, hindsight_minus_learned=remaining,
                  headroom_to_target_after_perfect_selection=target-posthoc['model'],
                  note='H[f] enters only retrospective scoring of each fixed list. The bound is inapplicable to a different list, a different seed policy, or a different map population.')
    file = OUT/'candidate-ceiling.json'
    file.write_text(json.dumps(result, indent=2)+'\n',encoding='utf-8')
    def ci(x):
        return f'[{x["ci95"][0]:.3f}, {x["ci95"][1]:.3f}]'
    text = [
        '# 理想计算下，下一步应把算力用在哪里','',
        '本页只使用八张开发图的 624 个共同发送帧。三个种子在每图内先取均值。所有波束均在指定发送帧评分，推理耗时不参与筛选。','',
        '| 同一批开发帧 | 三种子平均真实 WSR（bit/s/Hz） |','|---|---:|',
        f'| 同历史强因果 WMMSE | {ranked["baseline"]:.3f} |',
        f'| 当前 84 个候选，按预测条件速率排序 | {improvement["baseline"]:.3f} |',
        f'| 同一批候选，按学习的分数排序 | {ranked["model"]:.3f} |',
        f'| 事后知道真实信道，每帧从同一批候选选最佳 | {posthoc["model"]:.3f} |',
        f'| 对照均值提高 3% 所需分数 | {target:.3f} |','',
        f'学习排序的配对增量为 {improvement["difference"]:+.3f}，95% 开发区间 {ci(improvement)}。在各种子自己的固定候选集合中，完美排序至多再增加 {remaining["difference"]:.3f}。事后最佳三种子均值距离开发参考目标仍差 {target-posthoc["model"]:.3f}。真实下一帧仅用于计算这一上界，无法用于因果选束。此界只适用于这些候选及这些开发帧。','',
        '## 可区分两种瓶颈的后续实验','',
        '1. 固定 24 帧输入、候选数和求解预算，在训练图学习多组可能的交叉链路四端口相对方向。用它们生成一批新波束。先比较开发集的固定列表事后最好成绩，判断新提议是否覆盖了原来缺少的方向。',
        '2. 固定候选物理波束，只替换条件分布和选束器。按开发图检查实际干扰功率相对预测区间的覆盖率，以及所选波束与事后最佳波束之间的真实速率差。新增算力可用于更多联合信道样本和求解起点，是否保留由真实 WSR 决定。',
        '3. 分列无预训练骨干与完整骨干的配对结果。正式检验只用锁定配置。若检验后改变设计，未来的确认需要新的独立地图。','',
        '[逐种子与逐图证据](candidate-ceiling.json) · [方向修正分解](prediction/k8-residual-transfer/ablation.json) · [完整骨干配对消融](learned/final-ranker-backbone-ablation.json) · [逐轮复盘](ROUND_LOG.md)','',
        '复算命令为 `& .\\.research\\rt-env\\Scripts\\python.exe -m d2d_opt.candidate_ceiling`。']
    (OUT/'NEXT-EXPERIMENT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Candidate list ceiling',posthoc['model'],'development target',target)


if __name__ == '__main__':
    run()
