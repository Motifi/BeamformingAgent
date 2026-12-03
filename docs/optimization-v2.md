# 移动 D2D 同步历史优化实验复现

本轮沿用 `mobile-d2d-sync-variable-history-v1`。开发报告位于 DEVELOPMENT.md（`results/optimization-v2/DEVELOPMENT.md`），逐轮复盘（`results/optimization-v2/ROUND_LOG.md`） 保留未提高真实 WSR 的试验。独立的 [四帧旧协议](simulation.md) 和 [历史长度第一轮](history-study.md) 均可继续复算。

## 数据、单位与入参

从登记的 F 盘档案读取同步、无噪声的复数行信道。输入 `H[f-K:f]` 的轴依次为时间、Rx、Tx 和四个 Tx 端口，时间从早到晚。最末观测为决策帧 f−1，发送帧 f 晚 12 ms。速率计算使用行信道乘列波束，每个 Tx 的四个复系数的模方和为 0.0001 W。评分先在路线内均帧，再在图内均路线，然后均地图。开发时所有 K 使用同一批 624 帧。

主指标按理想交付计算。无论在当代硬件上花多长时间生成波束，每个发送帧都会获得对应的预测波束并完整计入真实 WSR。12 ms 规定的是预测跨度。时延实测用来说明当代实现的成本，不改变理想结果，也不构成对未来硬件能力的保证。

## 从冻结的逐帧波束重建报告

在项目根目录打开 PowerShell，项目所用 Python 解释器和预训练权重应当可用。

```powershell
$py = '.\.research\rt-env\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -m d2d_beamforming sync-audit
& $py -m unittest tests.test_optimization_v2 tests.test_variable_sync_csi tests.test_history_study
& $py -m d2d_opt.dev_review
& $py -m d2d_opt.report
```

`dev_review` 逐帧检查地图、路线和发送帧标识，重新计算每个 Tx 的功率、真实 WSR、首束复用与逐图差，再与波束文件内的存档分数比较。已有正式锁时，该命令只核验登记的选择表，`report` 读取同一冻结选择表绘图。开发区间对八张完整地图做 50,000 次成对重抽样。档案中的每个模型种子均有独立的分数和校验和。

## 复算强因果对照

K8 的训练监督误差修正采用固定的四端口预测残差与候选外推分歧。训练图用于拟合复线性回归系数和误差分布，开发子集用于选择缩放系数。选束只使用决策时刻可得的数据。下面的命令可以重新生成本轮 K8 的各层对照。复算会更新对应开发产物，建议在实验副本执行。

```powershell
& $py -m d2d_opt.predict_study confirm --k 8 --params '["fb",4,1e-5]'
& $py -m d2d_opt.predict_risk --k 8 --params '["fb",4,1e-5]'
& $py -m d2d_opt.predict_transfer
& $py -m d2d_opt.predict_transfer --refine
& $py -m d2d_opt.portfolio_run --k 8 --reference results/optimization-v2/prediction/k8-residual-transfer --tag k8-residual-transfer --steps 0 4 16 64
& $py -m d2d_opt.empirical_risk --k 8 --transfer --fit --screen --factors 0.5 1 1.5 --steps 0 4 16
& $py -m d2d_opt.empirical_risk --k 8 --transfer --factors 0.5 --steps 0 4 16 64
```

长历史的常规 WMMSE 对照使用 64 个 Sobol 样本、六个起点和 320 次更新。误差重采样对照使用训练残差排序表、共同抽样点、确定起点和普通高预算 WMMSE 热启动。其运行成本包括热启动的完整计算。

```powershell
foreach ($k in 16,24) {
  & $py -m d2d_opt.predict_study confirm --k $k --params '["multiscale",2.0,1e-5]'
  & $py -m d2d_opt.predict_risk --k $k --params '["multiscale",2.0,1e-5]'
  & $py -m d2d_opt.empirical_risk --k $k --fit --screen --factors 0.5 1 1.5 --steps 0 4 16
}
& $py -m d2d_opt.empirical_risk --k 16 --factors 0.5 --steps 0 4 16 64
& $py -m d2d_opt.empirical_risk --k 24 --factors 1 --steps 0 4 16 64
```

## 重放与独立重训

每个候选目录保存本次源代码、配置、训练抽样指纹、成本、开发分数及任务检查点。完整骨干为 LFM2.5-230M，预训练版本见种子 metrics.json 中的 revision。训练从预训练骨干和新的任务模块独立启动。以下示例复现 K8 的冻结求解头，并分别训练及验证速率排序器。排序器使用训练帧上每个候选的真实接收机速率。排序阶段的所有发射帧观测均来自骨干末层隐藏态。

```powershell
$base = 'results/optimization-v2/learned/hidden-fb-risk-t512'
& $py -m d2d_opt.learned_replay "$base/seed-0" "$base/seed-1" "$base/seed-2"
& $py -m d2d_opt.learned_replay "$base/seed-0" --retrain
& $py -m d2d_opt.rate_rank train --stride 4
& $py -m d2d_opt.rate_rank dev --stride 1
& $py -m d2d_opt.rate_rank fit --stride 4 --steps 512
& $py -m d2d_opt.rank_transfer export
& $py -m d2d_opt.rank_transfer score --seeds 0 1 2 --draws 32 --steps 12 --multiple
```

完整训练、开发回放和时延测量应分开。比较推理延迟时保持独占 GPU，计时范围从 CPU 历史窗口到 CPU 收到物理波束并同步。CUDA 图的构建和预热开销另外记录。快速求解器的内核精度、与原实现的逐帧差异和实际交付波束得分均单独留档。

```powershell
& $py -m d2d_opt.delivery_solver --policy k8-fb-4-1e-05-backtest-risk --risk --protected --draws 32 --steps 8
& $py -m d2d_opt.delivery_learned --name hidden-fb-risk-t512 --seeds 0 1 2
& $py -m d2d_opt.delivery_tables
```

## 最终 K24 训练、评分与实际成本

开发集上，最终三种子的长时平均真实 WSR 为 **44.45666 bit/s/Hz**。相同 K24 的强因果 WMMSE 为 **44.22654**，平均增加 **0.23012 bit/s/Hz（+0.5203%）**，八张开发地图配对 95% 区间 **[0.09371, 0.34835]**。完整的原始 CSI 开发复演及锁前检查见 开发复演记录（`results/optimization-v2/confirmation-dryrun/hidden-rate-transfer-hidden-multiscale-implicit-t1024-k24-n32-s8-multiple-matched-ranked/empirical-dev-scale1-n64-steps64-64/review.json`）。相同训练步数、相同原生求解头的历史长度效应另见 [K1 至 K24 配对曲线](../results/optimization-v2/history-paired.md)。

模型在每个决策帧读取完整 24 帧复数 CSI。数值 tokenizer 对最近 4、6、8、12、16、24 帧分别做因果外推，用窗口内两次回测加权。结构化头只读骨干末层隐藏态。冻结的 LFM2.5-230M 版本为 `9d2be5519834990d30996f878b6771cccbd24f2c`，可训练的 tokenizer 与头共 328,212 个参数。每个种子独立初始化任务模块，AdamW 学习率 0.0003，batch 8，1,024 步，训练中做 2 次可微求解更新，使用隐式梯度。损失为负真实 WSR 加 0.5 倍交叉链路投影功率的对数 Smooth L1 误差。第 512 步做开发评测，第 1,024 步统一取检查点。每次训练抽到 8,192 个不同发送帧，覆盖 12,480 个登记训练帧的 65.64%。训练配置与源码哈希（`results/optimization-v2/learned/hidden-multiscale-implicit-t1024-k24/seed-0/config.json`） · 多时标外推（`results/optimization-v2/learned/hidden-multiscale-implicit-t1024-k24/seed-0/learned_forecast.py`） · 损失和训练循环（`results/optimization-v2/learned/hidden-multiscale-implicit-t1024-k24/seed-0/learned_train.py`）

速率排序器另用训练地图上的 3,200 个发送帧。每条训练路线按 4 帧间隔取样，每帧在 16 个后验样本下做 3 次更新产生 14 个候选，用真实逐接收机速率监督。种子 0、1、2 分别从新参数训练 512 步，batch 24，各抽样 12,288 次。最终每帧从隐藏态解码 K24 历史，在六组后验设定上各产生 14 束，共 84 个候选。每组使用 32 个样本、8 次更新，依据对应种子的排序器估计加权速率选出一束。[候选生成与训练](../d2d_opt/rate_rank.py) · [最终评分](../d2d_opt/rank_transfer.py)

| 种子 | 原生 12 步 WSR | 最终排序 WSR | 骨干与头训练 s | 训练含原生开发评测 s | GPU 峰值分配 GiB | 排序器拟合及快速验证 s | 最终 624 帧候选生成、选束与评分 s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 44.33382 | 44.43666 | 161.26 | 192.67 | 3.134 | 2.57 | 144.75 |
| 1 | 44.32304 | 44.43880 | 225.15 | 267.57 | 3.131 | 1.26 | 129.43 |
| 2 | 44.32465 | 44.49452 | 168.56 | 201.06 | 3.131 | 1.22 | 146.36 |

骨干前向与任务头训练使用 NVIDIA GeForce RTX 5070 Ti。原生训练计时从训练循环开始，包含数据取样和优化步骤，总时长另计中途开发评测、写检查点与原生终评。共享的排序监督数据生成在训练面板用时 **189.93 s**，开发面板 **23.19 s**。最终评分列记录独立的 CPU 排序运行，包括候选生成和事后评分。隐藏态导出未单独计时。表内时间为各运行的墙钟时间，batch 1 时延见独占测量。逐种子原生指标（`results/optimization-v2/learned/hidden-multiscale-implicit-t1024-k24`） · 排序数据与拟合（`results/optimization-v2/rate-rank-latest24`） · 逐种子排序评分（`results/optimization-v2/rank-transfer-hidden-multiscale-implicit-t1024-k24`）

同 K 对照先以训练残差拟合条件风险，用 64 个高斯后验样本、6 个起点、320 步 WMMSE 生成热启动。再用 64 个经验残差样本、单位缩放，从 4 个干扰保护候选、MRT、泄漏起点和该热启动中求解 64 步。高斯风险拟合、开发子集调参及开发求解合计 **455.79 s**。在已有热启动的条件下，经验后验在 624 帧的完整更新轨迹运行 **78.75 s**。经验残差表的单独拟合时间未登记。冷启动实测需要计入两级求解。高斯对照成本（`results/optimization-v2/prediction/k24-multiscale-2.0-1e-05-backtest-risk/summary.json`） · 经验对照成本（`results/optimization-v2/empirical-risk-k24/dev-scale1-n64-steps64/summary.json`）

下面的 PowerShell 命令在**独立的实验副本**、项目根目录执行。使用登记的 F 盘训练和开发数据、本地预训练权重，以及随实验归档的种子配置和源码。若从最早的协议产物重建，先生成 [历史研究的开发参照与各 K 基线](history-study.md)，再执行本页“复算强因果对照”中的 K8 和 K24 命令。以下两条补齐 K24 模型构造与复演清单所用的定阶风险表。

```powershell
$py = '.\.research\rt-env\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -m d2d_opt.predict_study confirm --k 24 --params '["fb",12,0.0001]'
& $py -m d2d_opt.predict_risk --k 24 --params '["fb",12,0.0001]'
```

从归档代码独立重训，并将三个新检查点保留在单独的 `-refit` 目录供下游评分。加载器先校验种子源码、校准表和原检查点，归档训练入口再设置对应种子，从预训练骨干和新任务模块开始优化。每个种子完成后即核对原生开发分数。随后重新训练三个 K24 排序器，与新检查点逐种子配对重算选束。只需验证既有模型时，可以用 `d2d_opt.learned_replay` 加原始种子目录跳过训练。

```powershell
@'
import json
from pathlib import Path
import numpy as np
import torch
from d2d_history.data import load_routes
from d2d_opt.learned_replay import load_run

root = Path("results/optimization-v2/learned")
name = "hidden-multiscale-implicit-t1024-k24"
torch.set_num_threads(2)
train, dev = load_routes("train"), load_routes("dev")
for seed in (0, 1, 2):
    original, trainer, args, config, metrics = load_run(root / name / f"seed-{seed}")
    del original
    torch.cuda.empty_cache()
    assert args.restore is None and config["seed"] == seed
    args.name = name + "-refit"
    trainer.run(args, train, dev, seed)
    fitted = json.loads((root / args.name / f"seed-{seed}" / "metrics.json").read_bytes())
    np.testing.assert_allclose(fitted["wsr"], metrics["wsr"], rtol=2e-7, atol=2e-6)
'@ | & $py -
$model = 'hidden-multiscale-implicit-t1024-k24-refit'
& $py -m d2d_opt.rate_rank train --k 24 --latest --stride 4
& $py -m d2d_opt.rate_rank dev --k 24 --latest --stride 1
& $py -m d2d_opt.rate_rank fit --k 24 --latest --stride 4 --steps 512
& $py -m d2d_opt.rank_transfer export --model $model --seeds 0 1 2
& $py -m d2d_opt.rank_transfer score --model $model --seeds 0 1 2 --draws 32 --steps 8 --multiple --matched
```

在保有原始开发归档和已登记哈希的副本，以下命令从原始开发 CSI 重建对照与三个模型的物理发送波束，并重算整图配对统计。它们也校验检查点、匹配排序器及后验文件。使用已重新训练的副本时，应先对照归档核验分数。参数内容相同的独立序列化文件可能有不同字节哈希。

```powershell
$candidate = 'hidden-rate-transfer-hidden-multiscale-implicit-t1024-k24-n32-s8-multiple-matched-ranked'
& $py -m d2d_opt.confirmation_control --k 24
& $py -m d2d_opt.confirmation bind-control --candidate $candidate
foreach ($s in 0,1,2) {
  & $py -m d2d_opt.confirmation replay --candidate $candidate --role $s
}
& $py -m d2d_opt.confirmation review --candidate $candidate
```

## 正式评估边界

上述命令均在训练和开发地图运行。评估器先对选中配置从原始开发 CSI 重放三种子和最强同历史对照。满足登记门槛后才允许锁定。在正式统计中先在每张图内平均三个检查点，随后在两类登记场景中分别按整张地图重抽样。独立地图只执行一次正式评估。任何事后修改均需要另一批地图确认。

## 论文表述边界

有限步数的可训练 WMMSE 已有公开研究，例如 [Pellaco、Bengtsson 和 Jaldén 的深度展开研究](https://arxiv.org/abs/2006.08448)。本实验能检验的是在同步历史、固定每 Tx 功率和 12 ms 预测跨度下，加入历史方向估计、训练误差分布、联合初始化或骨干适配，各自为真实速率贡献多少。开发集八张图及未校正选择偏差的区间不能代替跨地图确认。
