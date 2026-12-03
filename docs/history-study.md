# 可变历史同步 CSI 实验

协议 `mobile-d2d-sync-variable-history-v1` 用训练集的 160 图、开发集的 8 图比较历史长度。每个发送时刻 `f` 的输入为完整 `H[f-K:f]`，按从旧到新排列，轴序为 `[历史帧, Rx, Tx, 端口]`。决策发生在 `f−1`，发送发生在 12 ms 后。输出为物理复波束 `W[Tx, 端口]`，每个 Tx 的行功率为 0.1 mW。接收功率用复数行信道直接相乘，等于 `abs(H[f,r,j,:] @ W[f,j,:])**2`。算法只读取窗口与登记系统量。训练标签与评分使用 `H[f]`。[数值协议](../protocol/history-csi-v1.json) · [比较与统计规则](../protocol/history-study-v1.json)

主指标以 bit/s/Hz 表示。先取同一路线所有登记帧的平均，再在图内等权平均路线，最后等权平均地图。单快照与全部长历史使用相同的 `(map, route, f)`。每条开发路线用本方法第 25 帧的首束复用到该路线全部 39 帧，给出静态对照。时延单列，从已获得的 CSI 打包到物理波束就绪计时。

## 复算输入、参照与方向诊断

从仓库根目录使用本机 `.research/rt-env/Scripts/python.exe` 运行下列模块。实测环境为 Python 3.12.10、NumPy 2.2.6、SciPy 1.18.1、Matplotlib 3.11.2、PyTorch 2.9.1+cu130 和 Transformers 5.24.0。SciPy 提供后验抽样，Matplotlib 用于画图。F 盘数据根由 `.research/data-root.txt` 或 `BEAMFORMING_DATA_ROOT` 指定。[骨干依赖](../requirements-gpu.txt)

```powershell
$py = '.\.research\rt-env\Scripts\python.exe'
& $py -m d2d_beamforming sync-audit
& $py -m d2d_history.audit --write-results
& $py -m d2d_history.mechanism
& $py -m d2d_history.spatial_diagnostic
```

窗口审计逐一核对训练和开发的复数系数、帧序、存储隔离以及对截断输入的一致性。双参照从带 SHA-256 的源帧 WMMSE 波束重新对齐到 624 帧，在原始行信道上复算。`mechanism` 固定旧波束，分别替换干扰方向和增益。`spatial_diagnostic` 量化因果预测的交叉链路复数误差、方向距离，以及固定波束下干扰加噪声功率的预测误差。使用发送帧分量的替换实验均只作事后归因。

## 训练与对照

每个训练任务从固定修订的 LFM2.5-230M 骨干以及新初始化的 tokenizer 和求解头启动。骨干接收 64 个链路 token 和 16 个收发查询 token，求解头读取末层隐状态。固定种子的训练表按完整训练面板无放回打乱，每轮重排。相同预算、种子的不同配置共用采样表，可由 `config.json` 的 SHA-256 核对。每个目录保存实际抽取的图、路线与不同帧数、学习曲线、检查点哈希和开发波束。

```powershell
& $py -m d2d_history.train --k 1 4 8 16 --seeds 0 1 2 --steps 512 --batch 16
& $py -m d2d_history.train --k 24 --seeds 0 1 2 --steps 512 --batch 16
& $py -m d2d_history.model_study ablate --include24
& $py -m d2d_history.model_study extend-multi --include24
& $py -m d2d_history.forecast_encoding --k 1 4 8 16 24 --seeds 0 1 2
& $py -m d2d_history.forecast_encoding --k 8 --auxiliary 8 --seeds 0 1 2
& $py -m d2d_history.forecast_study
& $py -m d2d_history.forecast_encoding --k 1 4 16 24 --auxiliary 8 --seeds 0 1 2
& $py -m d2d_history.model_study match-forecast
& $py -m d2d_history.model_range --k 4 --steps 512 --seeds 0 1 2
& $py -m d2d_history.model_range --ar --k 8 --steps 512 --seeds 0 1 2
& $py -m d2d_history.model_range --ar --k 8 --steps 4096 --seeds 0 1 2
& $py -m d2d_history.model_study wide-controls
```

显式外推编码把同一段历史估计的下一帧 CSI 送入数值 tokenizer。K=1 使用零阶保持。K≥4 使用每条链路独立拟合、四端口共享系数的复自回归。全部真实历史快照仍进入编码。K=24 时，最老槽的投影按邻近两个时滞投影线性外推，从而容纳 24 个实测槽和 1 个预测槽，维持相同的可训练参数数目。求解头沿用相同的结构和每 Tx 功率。具体入选的较长训练与消融命令见开发结果（`results/history-v1/REPORT.md`）。

训练入口会识别已完成的实验。要在新目录重训，请使用独立工作副本，配置同一份预训练权重、数据根和诊断波束。`config.json` 记录各次运行实际使用的源码哈希，较早版编码和读出代码按哈希保存于 `results/history-v1/source-snapshots/`。`*.pt` 保存在本机，按仓库约定从 Git 追踪中排除。

同信息 WMMSE 的条件均值、复数协方差、训练拟合参数和逐帧波束保存在 `results/history-v1/baseline/kK/`，其哈希见各 K 的 `summary.json`。以下命令验证公式并重算全部五种长度。需要重新生成后验和波束时，使用基线报告中的逐 K 命令（`results/history-v1/baseline/REPORT.md`）。

```powershell
& $py -m d2d_history.baseline_verify
& $py -m d2d_history.baseline_report --include-k24
```

## 独立物理重评分

```powershell
& $py -m d2d_history
```

`rescore` 从 F 盘重新读取开发真值，逐一核对波束存档中的地图、路线、发送帧、功率，并重新计算逐帧更新和首束复用。`tables` 读取重评分结果，写主表、历史曲线、关键配对差和逐图逐种子结果。开发区间对 8 张整图做配对重抽样，用于描述这些开发图。正式留出统计按两类场景分别重抽整张地图，先在图内平均 3 个模型种子。

可用 `python -m d2d_history.replay <checkpoint.pt>` 从预训练权重与指定任务检查点重生开发成绩，加 `--latency` 会测量全部 624 个开发帧的 batch 1 端到端时延并复核 batch 1 波束得分。旧四快照实验可继续通过原有入口复算。[四帧协议](simulation.md) · [异步归档复算](reproduce.md)

以下命令读取主表实际选出的模型，复核其原始历史顺序、求解头分量、训练图终点评分及单帧时延。先结束训练及 GPU 批量推理，再执行计时。每个调用生成的波束都回传 CPU，计时包括实部/虚部和幅度打包、CPU 到 GPU 传输、因果外推、完整骨干、求解与回传。各路线原始信道已提前读入内存。

```powershell
$chosen = (Get-Content results/history-v1/paired-results.json -Raw | ConvertFrom-Json).selected
$ckpts = Get-ChildItem "results/history-v1/model/$chosen/seed-*/checkpoint.pt" | Sort-Object FullName | ForEach-Object FullName
& $py -m d2d_history.order_ablation --hold-forecast $ckpts
& $py -m d2d_history.model_solver_probe $ckpts
& $py -m d2d_history.physical_readout $ckpts
& $py -m d2d_history.model_generalization $ckpts
foreach ($ckpt in $ckpts) { & $py -m d2d_history.replay $ckpt --latency }
& $py -m d2d_history
& $py -m d2d_history.archive
```
