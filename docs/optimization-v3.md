# 同步历史新路线的训练与复算

本轮只在登记的 160 张训练图和 8 张开发图上开发。物理协议沿用 `mobile-d2d-sync-variable-history-v1`。观测为按时间从早到晚排列的完整复数 `H[f-24:f, rx, tx, port]`，输出 `W[tx,port]`，逐发射机功率为 0.0001 W。目标帧距最后一次观测相隔 12 ms，所有目标帧均计入理想交付结果。WSR 按帧、路线、地图依次平均。开发主表（`results/optimization-v3/DEVELOPMENT.md`） · [既有正式结果](../results/optimization-v2/RESULTS.md)

## 从实际波束复算

在项目根目录运行下列 PowerShell 命令。现有三种子全部完成的配置进入开发总表。主表以相同机制的三种子均值选择对照与模型，按地图配对。开发选择后的区间用于描述八张地图，独立检验需要先锁定配置。开发重训建议使用本项目的独立副本，以保留当前证据。

```powershell
$py = '.\.research\rt-env\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -m d2d_opt.v3_report
& $py -m d2d_opt.v3_mixed_replay --seeds 0
& $py -m d2d_opt.v3_mixed_replay --seeds 0 1 2 --full
```

末层隐藏态复演包括数值载体、方向估计、后验创新、每个物理候选及最终选束。完整复演还对单帧输入进行未来信道替换和截断干预。事后评分始终使用登记的原始接收机权重、噪声和真实行信道。物理波束按复数模方和检查逐 Tx 功率。

## 建立数据与对照

使用原始物理 CSI 的新后验和同后验 WMMSE 可以独立运行。首先参照分支报告的命令训练三个方向网络，拟合训练路线的空间误差分布，并生成开发观测、候选与检查点。对每个查询的训练特征排除同图检索时，地图编号只用作训练数据排除条件。神经方向与经验 WMMSE（`results/optimization-v3/directions/README.md`） · 窗口内误差校准（`results/optimization-v3/local-risk/README.md`） · 相位与 Gram 外推消融（`results/optimization-v3/gram/README.md`）

下列命令复用上一轮按种子独立训练的 230M 骨干读出及其匹配排序器。弱空间模式先沿 24 帧的四个右奇异向量分解时间序列，各自拟合多个时间尺度。联合选束进一步改变候选的空间中心、后验方差与接收机求解权重。强对照也能使用同样的空间中心和混合后验。

```powershell
& $py -m d2d_opt.v3_spatial_eval --seeds 0 1 2
& $py -m d2d_opt.v3_mixed_solver --seeds 0 1 2
& $py -m d2d_opt.v3_mixed_control --seeds 0 1 2 --workers 2
```

## 训练条件功率与速率估计

把候选波束投影到每条历史链路，可得到该波束看见的时间序列。第一种排序器学习下一帧链路的投影功率分布。第二种校准器保留训练路线创新的联合样本，在对数功率上学习尺度和偏移，并监督各接收机的真实速率。两者各自使用 1,600 个训练发送帧，每个种子 512 次 AdamW 更新、每步 8 帧。各运行文件记录实际训练秒数和学习曲线。

```powershell
& $py -m d2d_opt.v3_projection_data --stride 8
& $py -m d2d_opt.v3_projection_train --stride 8 --steps 512 --seeds 0 1 2
& $py -m d2d_opt.v3_projection_eval --seeds 0 1 2
& $py -m d2d_opt.v3_joint_calibration prepare
& $py -m d2d_opt.v3_joint_calibration fit
& $py -m d2d_opt.v3_joint_calibration dev
& $py -m d2d_opt.v3_coordinate_field --seeds 0 1 2
& $py -m d2d_opt.v3_continuous --seeds 0 1 2
& $py -m d2d_opt.v3_scenarios --seeds 0 1 2
& $py -m d2d_opt.v3_full_rank --seeds 0 1 2
```

逐发射机搜索将各发送端已有四维波束重新组合。连续更新从原 196 束中取五种起点，在每个发射端的单位功率球上沿条件速率上升方向提出新束。两个实验都同时报告实际选择、固定集合事后上限和计算耗时。

## 骨干与空间模式实验

模式网络根据完整复数序列，学习对不同空间分量作方向修正。冻结、LoRA、恒等映射三组使用相同时间窗、抽样和监督，任务投影和读出均重新初始化。独立性按地图评估。

```powershell
& $py -m d2d_opt.v3_mode_network prepare
& $py -m d2d_opt.v3_mode_network fit
& $py -m d2d_opt.v3_mode_eval --seeds 0 1 2
& $py -m d2d_opt.v3_backbone_modes --seeds 0 1 2 --steps 512
& $py -m d2d_opt.v3_backbone_eval --seeds 0 1 2 --steps 512
& $py -m d2d_opt.v3_identity_chain --stage build --seeds 0 1 2
& $py -m d2d_opt.v3_identity_chain --stage evaluate --seeds 0 1 2
& $py -m d2d_opt.v3_beam_blend --identity --seeds 0 1 2
```

全系统恒等消融在训练时用恒等映射跳过骨干上下文运算，新任务参数的样本、预算、优化器和历史长度与完整骨干匹配。随后重新生成原始锚、全部物理候选和最后输出。另一项独立空间模式读出实验使用 3,200 个不同训练帧，各上下文均独立训练 512 次 AdamW 更新，每步 8 帧。验证阶段为每行打分的 196 束固定时，可单独测量新空间模式读出的贡献。分轮开发成本和曲线（`results/optimization-v3/ROUND_LOG.md`）

## 相同后验、信息替换和时延

WMMSE 控制直接消费与联合情景求解器相同的 64 个完整信道样本。每次求解前校验后验及其训练来源。取训练路径的偶数和奇数创新子集生成和排序候选；WMMSE 可以使用完整的 64 个样本。构造离线信息替换时，先固定 196 个因果物理波束；只有替换实验的评分分支能够读目标真实信道。求解预算曲线（`results/optimization-v3/doppler/scenario-control/tables.md`） · [四端口方向和幅度的配对分解](../results/optimization-v3/oracle-components/README.md)

```powershell
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_doppler_control --seed $seed --workers 2 }
& $py -m d2d_opt.v3_doppler_control_report
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_doppler_long_control --seed $seed --mode both --workers 2 }
& $py -m d2d_opt.v3_oracle_components
& $py -m d2d_opt.propagator_study
foreach ($seed in 1,2) { & $py -m d2d_opt.propagator_seed_centers --seed $seed }
foreach ($seed in 0,1,2) { & $py -m d2d_opt.propagator_solve --seed $seed --workers 2 }
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_doppler_propagator_long --seed $seed --budgets 1024 2048 4096 --workers 2 }
foreach ($seed in 0,1,2) { & $py -m d2d_opt.propagator_scenarios --seed $seed }
& $py -m d2d_opt.v3_link_neighbors
& $py -m d2d_opt.v3_leakage_fit --seeds 0 1 2
& $py -m d2d_opt.v3_beam_blend --seeds 0 1 2
& $py -m d2d_opt.v3_attribution
& $py -m d2d_opt.v3_history_regimes
& $py -m d2d_opt.v3_attribution --candidate 'propagator/{branch}dev-scenarios-corrected.npz' --candidate-field mixed --control 'propagator/{branch}dev-wmmse.npz' --control-field empirical256 --report attribution-propagator
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_coordinate_runtime --seed $seed }
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_scenario_runtime --seed $seed }
foreach ($seed in 0,1,2) { & $py -m d2d_opt.v3_blend_runtime --seed $seed }
& $py -m d2d_opt.v3_report
& $py -m d2d_opt.v3_rounds
& $py -m d2d_opt.v3_results
```

端到端交付计时从主机上的复数 CSI 窗口开始，至主机获得满足逐 Tx 功率约束的物理波束结束。初始化、首次请求、热请求和当时机器负载独立记录。开发图均来自随机建筑生成器。新独立面板另含街道网格场景。

最终组合的两个端点是原联合情景模型的发送束以及从第 256 步获胜起点延续至 1,024 步的 WMMSE 发送束。所有插值、逐发射机选择和 4 个进一步 WMMSE 解都在相同历史条件下产生。双轴传播器属于另一次独立的波束和后验实验。最终开发结论（`results/optimization-v3/RESULTS.md`） · 已实测的长预算收敛及训练成本（`results/optimization-v3/doppler/scenario-control/extended/reproduction.md`）

可信度检查包括 196 束原始决策路径在三个种子上的全部 624 帧重放。逐发射机波束投影与归档完全一致，最大功率误差为 8.14×10⁻²⁰ W。替换或截去发送帧及以后 CSI，每个种子的确定性测试输出逐位一致。种子 0 重放（`results/optimization-v3/mixed-solver/seed-0/replay-complete.json`） · 种子 1 重放（`results/optimization-v3/mixed-solver/seed-1/replay-complete.json`） · 种子 2 重放（`results/optimization-v3/mixed-solver/seed-2/replay-complete.json`）

## 论文比较范围

已有研究使用 Prony 方法利用角度、时延与多普勒结构预测移动信道，也有研究学习部分 CSI 条件下的稳健波束。这里可以直接验证的研究问题是四端口、单子载波的完整历史能否预测下一帧零陷附近的干扰功率，以及由此带来的长期真实 WSR 能有多少超过同信息高预算 WMMSE。[Yin 等的角度–时延信道预测](https://arxiv.org/abs/1912.11330) · [不完全 CSI 下的学习型稳健波束研究](https://arxiv.org/abs/2103.01602)

新的 12 张独立地图已从预登记的种子生成并封存，包含两个场景家族各六张图。独立地图登记与文件哈希（`results/optimization-v3/independent-maps.md`）
