"""Write the paired development round ledger and publication-sized diagnostic figure."""
import numpy as np
from .v3_report import OUT,SEEDS,read


def times(template,field):
    vals=[float(read(OUT/template.format(s=s))[field]) for s in SEEDS]
    return f'{min(vals):.1f}–{max(vals):.1f} s'


def main():
    d=read(OUT/'comparison.json');rows=d['comparisons'];ctrl=d['strongest_control'];base=rows[d['winner']]['baseline']
    rounds=[('分离较弱的空间模式','空间模式 126 束',None,'','spatial-modes/seed-{s}/summary.json','seconds','扩展候选均值，检查是否增加好束。'),
        ('学习四端口方向与联合误差','联合创新 76 束','directions/seed-{s}/fit.json','seconds','directions/seed-{s}/development.json','seconds','3,200 个独立训练帧，每种子 12 轮。'),
        ('投影功率和速率校准','76 束匹配训练校准','joint-calibration/s8-t512/seed-{s}/fit.json','seconds',None,'','1,600 个独立帧，512 次更新。比较同一组候选。'),
        ('增加起点、风险尺度和接收机权重','196 束学习排序',None,'','mixed-solver/seed-{s}/summary.json','seconds','沿用同一骨干及排序器。给对照相同后验。'),
        ('连续修正候选波束','连续修正 mixed',None,'','continuous/seed-{s}/summary.json','seconds','5 个起点，分别按 3 种校准强度更新。'),
        ('重新组合八个发射端的方向','逐发射机搜索 expanded-0.5',None,'','coordinate-field/seed-{s}/summary.json','seconds','两次坐标遍历，候选数从 196 扩至 332。'),
        ('求解不同的完整信道情景','联合情景 mixed',None,'','scenarios/seed-{s}/summary.json','seconds','96 个条件情景，2 个起点，192 个新候选；全组 402 束。'),
        ('等预算冻结上下文','独立模式读出 frozen fixed','backbone-modes/frozen-s4-t512/seed-{s}/train.json','seconds',None,'','3,200 帧，512×8 次抽样。共享原始 196 束。'),
        ('等预算 LoRA 上下文','独立模式读出 lora fixed','backbone-modes/lora-s4-t512/seed-{s}/train.json','seconds',None,'','与冻结骨干使用相同采样和求解。'),
        ('等预算恒等上下文','独立模式读出 identity fixed','backbone-modes/identity-s4-t512/seed-{s}/train.json','seconds',None,'','独立模式读出，保留相同的数字通道。'),
        ('完全放开短名单','全候选排序 full-mixed',None,'','full-ranking/seed-{s}/summary.json','seconds','同一评分器在所有 402 束上决策；保留相同短名单的配对结果。'),
        ('空间与时间传播极点成对估计','双轴传播器情景 mixed',None,'',None,'','960 个训练帧，160 张图；用训练图内部留出的地图选择估计器。'),
        ('协调强 WMMSE 束与模型束','双起点协调 learned-polished',None,'','beam-blend/seed-{s}/summary.json','seconds','每个发送端允许独立插值，两个端点和两个候选均提供给 WMMSE 继续精修 128 步。'),
        ('贯穿全部求解阶段改用恒等编码','整套恒等编码 mixed',None,'','identity-chain/seed-{s}/summary.json','seconds','单独训练的恒等编码任务模块；重建每个初束、后验和最终选择。'),
        ('在强束附近以干扰与真实速率拟合传播方向','按强束干扰拟合 fit','leakage-fit/seed-{s}/fit.json','seconds',None,'','960 个训练帧、25 个受控扰动，768×20 次抽样；在固定 196 束上验证。')]
    lines=['# 开发实验复盘','','12 ms 固定为最后一个观测至目标发送帧的预测跨度。以下各轮均对完整 624 帧评分。训练耗时与新增阶段的开发墙钟分开记录，三种子列给出最短至最长耗时。共享训练、特征制备及前序求解耗时单独登记。', '',
           f'同一评测口径下，当前最强对照为 {ctrl}，三种子均值 {base:.4f} bit/s/Hz。表中各轮的差统一相对此对照回算。', '',
           '| 检验的假设 | WSR | 与最强对照差 | 每种子训练 | 新增开发阶段 | 数据和预算 |','|---|---:|---:|---:|---:|---|']
    for name,key,train,tf,dev,df,note in rounds:
        if key not in rows:continue
        val=rows[key]['model'];cost=times(train,tf) if train else '沿用已训练模块'
        try:wall=times(dev,df) if dev else '见逐种子归档'
        except KeyError:wall='见逐种子归档'
        lines.append(f'| {name} | {val:.4f} | {val-base:+.4f} | {cost} | {wall} | {note} |')
    lines+=['','联合功率校准的训练候选制备耗时 268.58 s，方向网络训练库制备耗时 37.98 s。拟合多普勒权重前的训练基制备耗时 85.40 s。初束、超参数比较、训练种子及求解起点各自保留。以上开发阶段墙钟不能换算为交付时延。[多普勒与联合误差的成本](doppler/scenario-control/tables.md)', '',
            '## 误差定位与路线决策','',
            '直接从求解头修正强初束时，使用全部 12,480 个训练帧可改善干扰预测。训练端与推理端采用相同初束后，仍未在同后验实验中可靠优于 WMMSE。比较纯 WSR、附加干扰场监督及优化器教师后，教师没有贡献稳定的额外 WSR。[直接波束头消融](beam/reproduce.md)', '',
            '在固定 196 束中，替换真实干扰链路的四端口方向可量出剩余方向误差的机会。对幅度、直达链路和全部行分别干预可避免把归因混入候选生成。这个诊断只使用开发集，结果单列为事后信息价值。[方向与幅度替换](oracle-components/README.md)', '',
            '高预算同后验 WMMSE 获得了方向预测和局部不确定性校准带来的大部分改善。当前因果选束距离预登记的 3% 尚有差距，封存的新地图留给下一次独立检验。[融合后验与收敛](doppler/scenario-control/tables.md) · [独立地图清单](independent-maps.md)', '',
            '[开发主表与逐图结果](DEVELOPMENT.md) · [训练及复算命令](../../docs/optimization-v3.md)']
    neighbour=OUT/'link-neighbors/seed-0/development.json'
    if neighbour.is_file():
        n=read(neighbour);p=n['paired']
        lines+=['','## 训练图近邻的单种子筛查','',f'将各训练链路的空间时间序列与当前窗口匹配，在 {n["calibration_maps"]} 张训练图上选择残差混合权重。使用 160 张图、{n["training_links"]:,} 条有效训练链路记录，指标在固定 196 束上由 {p["baseline"]:.4f} 变为 {p["model"]:.4f}，差 {p["difference"]:+.4f}，95% 区间 [{p["ci95"][0]:+.4f}, {p["ci95"][1]:+.4f}]。本轮保留为负结果；种子 0 实耗 {n["seconds"]:.1f} s。[开发数据](link-neighbors/seed-0/development.json)']
    (OUT/'ROUND_LOG.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    plot(d)


def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    p=read(OUT/'oracle-components/paired.json')['paired']
    rows=data['comparisons'];best=rows[data['winner']];base=best['baseline']
    fig,(left,right)=plt.subplots(1,2,figsize=(10.4,4.8),layout='constrained',gridspec_kw={'width_ratios':[1.1,1.]})
    key=['196 束学习排序','连续修正 mixed','逐发射机搜索 expanded-0.5','联合情景 mixed']
    labels=['196 candidates','Continuous refinement','Tx-wise recombination','Channel scenarios']
    if '全候选排序 full-mixed' in rows:key.append('全候选排序 full-mixed');labels.append('Unpruned search')
    if '双轴传播器情景 mixed' in rows:key.append('双轴传播器情景 mixed');labels.append('Space-time prediction')
    if '双起点协调 learned-polished' in rows:key.append('双起点协调 learned-polished');labels.append('Joint beam refinement')
    for i,k in enumerate(key):
        v=rows[k];lo,hi=v['ci95'];d=v['difference'];left.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',capsize=3,color='#136d80')
    left.axvline(0,color='.5',lw=1);left.set_yticks(range(len(key)),labels);left.invert_yaxis()
    left.set_title('Causal policies vs same-history WMMSE',fontsize=11);left.set_xlabel('Paired WSR difference (bit/s/Hz)')
    for i,(k,name) in enumerate([('oracle-all-gains','All link gains'),('oracle-direct-directions','Desired-link directions'),('oracle-cross-directions','Interference directions'),('oracle-all-rows','All future CSI')]):
        v=p[k];d=v['difference'];lo,hi=v['ci95'];right.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',capsize=3,color='#a65322',label=name)
    right.set_yticks(range(4),['All link gains','Desired-link directions','Interference directions','All future CSI']);right.invert_yaxis()
    right.axvline(0,color='.5',lw=1);right.set_title('Offline information value on 196 beams',fontsize=11);right.set_xlabel('WSR gain over causal ranking (bit/s/Hz)')
    for ax in (left,right):ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.20)
    fig.suptitle(f'624 development frames, K = 24, ideal delivery  |  WMMSE = {base:.3f} bit/s/Hz',fontsize=12)
    fig.savefig(OUT/'direction-and-policy.png',dpi=200);plt.close(fig)


if __name__=='__main__':main()
