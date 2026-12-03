# Inkling 波束赋形模型

新模型链路为 **历史 CSI → 专用数值 tokenizer → 完整 Inkling 2 Mini NF4 骨干 → 结构化求解头 → W**。
包为 [d2d_inkling](../d2d_inkling)，与原 WMMSE 复算入口 [d2d_beamforming](../d2d_beamforming) 并存。
本文件记录复制即可运行的命令与本机实测结果。

旧异步实验的已存波束、训练检查点和报告仍可用于复核。本机已清理 Inkling 2 Mini NF4 和 Delphi 273M 的预训练权重副本。重跑旧模型的推理或训练前，可从固定版本恢复所需权重。[旧实验的权重恢复命令](reproduce.md#从固定版本恢复旧预训练权重)

### 2026 年的小型预训练骨干

同一个数值 tokenizer 和结构化求解头也可搭配完整的 Marin Delphi 273M 或 Liquid AI LFM2.5 230M Base。两者分别使用 768 和 1024 维隐藏状态。每次训练从固定的预训练权重和新初始化的任务模块开始。可用 Hugging Face CLI 重建项目内的权重目录。

```powershell
hf download marin-community/delphi-3e20-273Mparams-223Btokens --revision ed94c48deb1d5db5a5cfe55e95abb9fccbdfcbe0 --local-dir .research/pretrained/delphi-273m
hf download LiquidAI/LFM2.5-230M-Base --revision 9d2be5519834990d30996f878b6771cccbd24f2c --local-dir .research/pretrained/lfm2-230m
```

在 `train` 命令中用 `--backbone delphi-273m` 或 `--backbone lfm2-230m` 选择骨干。`score` 可根据训练检查点恢复所用骨干。下面的短训与开发集评分示例使用独立输出目录。

```powershell
.research/rt-env/Scripts/python.exe -m d2d_inkling train --backbone delphi-273m --quick --steps 6 --batch 1 --out results/inkling/runs/delphi-quick
.research/rt-env/Scripts/python.exe -m d2d_inkling score --panel dev --checkpoint results/inkling/runs/delphi-quick/checkpoint-final.pt --batch-size 8 --latency-frames 32 --write-summary --out results/inkling/score/delphi-quick
```

LFM2.5 230M 的新训练在命令行默认使用 AdamW，并将收发角色和直达/干扰标记的初始幅度乘以 0.02。在固定预算的两个种子上，这一配置分别得到 12.320 和 12.323 bit/s/Hz。运行 `python -m scripts.run_lfm_training_study` 可复现全部八组训练。逐阶段分数、实际观察的训练帧数和首帧波束复用对照见开发集配对实验（`results/lfm2-230m/studies/architecture-optimizer-v1/study-report.md`）。

2026-12-01 在 RTX 5070 Ti 上使用 `--steps 60 --batch 1 --seed 0` 训练上述两款骨干。复现这次 LFM 短训时需显式设置 `--role-init-scale 1`。第一阶段冻结骨干 60 步，第二阶段增加 20 步 BF16 骨干上的 LoRA 训练。评分覆盖相同的 8 张开发地图、16 条轨迹、624 个发送帧。下表的时延为第二阶段检查点在开发面板前 64 帧上的逐帧计时，从打包导频到取回波束，包含首次调用。WSR 采用理想交付假设。

| 骨干 | 冻结阶段 WSR | LoRA 阶段 WSR | LoRA 阶段复用每条轨迹首帧波束的 WSR | P50 / P95 延迟 | 12 ms 内交付 |
|---|---:|---:|---:|---:|---:|
| Delphi 273M（`results/delphi-273m/score/pilot-s0-stage2-lora/score-dev.json`） | 3.8204 | 4.4740 | 4.4988 | 35.25 / 44.40 ms | 0/64 |
| LFM2.5 230M（`results/lfm2-230m/score/pilot-s0-stage2-lora/score-dev.json`） | 3.5227 | 4.6611 | 4.6203 | 45.08 / 48.09 ms | 0/64 |

WSR 单位为 bit/s/Hz。首帧复用结果按每条轨迹的首个评分波束，在同一组真实发送信道上重新计算。本机 LFM2.5 使用 Transformers 的 PyTorch 参考卷积。两次运行包含标准化拟合和训练内开发集评估，分别耗时 110.9 秒和 116.3 秒。Delphi 训练摘要（`results/delphi-273m/runs/pilot-s0/train-summary.json`） · LFM2.5 训练摘要（`results/lfm2-230m/runs/pilot-s0/train-summary.json`）

## 环境

固定实验环境为仓库自带的 `.research/rt-env`（Python 3.12、NumPy 2.2.6、PyTorch 2.9.1+cu130、
transformers 5.24.0、bitsandbytes 0.50.2）。基线复算只需 NumPy：

```bash
.research/rt-env/Scripts/python.exe -m pip install -r requirements.txt
.research/rt-env/Scripts/python.exe -m d2d_beamforming          # 期望 26.4878698473 bit/s/Hz
```

涉及真实 NF4 骨干的命令需要 bitsandbytes 的扩展包目录，并用 `expandable_segments` 降低
16 GiB 显存下的碎片：

```bash
$env:PYTHONPATH = "$PWD\.research\runtime\packages;$PWD\.research\runtime\triton-packages"
$env:PYTORCH_ALLOC_CONF = "expandable_segments:True"
```

## 1. 校验固定骨干

```bash
.research/rt-env/Scripts/python.exe scripts/inkling_weights.py --verify-only
.research/rt-env/Scripts/python.exe scripts/inkling_verify.py
```

本机实测（RTX 5070 Ti 16 GiB，report: results/inkling/backbone-verify.json（`results/inkling/backbone-verify.json`））：

| 检查 | 结果 |
|---|---|
| 固定修订 `22035f8b…` 四分片哈希 | 通过（6 个文件） |
| 加载文本解码器 | 10.29 s；missing=0、mismatched=0；unexpected=663（422 视觉塔 + lm_head + 240 专家伴生张量，均由本模型加载器消费）；加载后 torch 峰值 12,979 MiB |
| 量化后端 | bitsandbytes 0.50.2；224 个 `Params4bit`（含 48 专家张量）、176 个 `Linear4bit` |
| 专家反量化正确性 | 逐专家切片与 bnb 全张量反量化**逐位一致**（max abs diff 0.0）；全量-逐专家前向**逐位一致**（128 专家命中） |
| batch=1 前向 | 输出 (1,80,2304) float32 有限；p50 7.26 s、p95 12.52 s（10 次）；峰值增量 1,980 MiB |
| batch=1 反向 | 输入梯度有限非零（范数 7503）；fwd+bwd 30.50 s；峰值增量 3,483 MiB；冻结参数不变 |
| QLoRA | 16 个适配器（层 20–23 × q/k/v/o）；初始增量**逐位为零**；零初始化时 lora_B 梯度有限非零、lora_A 按构造为零；非退化适配器下 32 个 LoRA 参数梯度全部有限非零；反向 30.79 s；冻结参数不变 |

### 专家加载实现要点

该检查点的路由专家以**单个平铺 NF4 uint8 张量**存储（`mlp.experts.gate_up_proj/down_proj`，
键名无 `.weight` 后缀），transformers 5.24.0 的 bnb 反序列化器不匹配。`d2d_inkling/backbone.py`
依次：(1) 把量化配置复制到文本子配置，使 bnb 以**预量化**模式加载注意力等 176 个 `Linear4bit`；
(2) 以平铺 uint8 骨架让专家张量 1:1 载入，再由分片伴生张量重建 48 个 `Params4bit`；
(3) 前向每层一次性反量化全部专家（约 48 次 bnb 调用/帧，而非逐专家约 6,100 次），反向用
`torch.utils.checkpoint` 重算，权重不跨层保留。逐位一致性由 verify 脚本断言。

## 2. 训练

两阶段：先冻结骨干训练 tokenizer、查询与求解头（任务模块 LR 3e-4、梯度裁剪 1）；第二阶段在
最后四个独立解码层（20–23）的注意力 q/k/v/o 线性投影上挂 QLoRA（rank 8、alpha 16、零初始增量、
LR 1e-4）并联合训练。主损失为发送帧负真实 WSR。按训练地图 → 轨迹 → 有效帧采样，160 张训练地图，
8 张开发地图选型（f=25..63）。
固定功率波束和链路主方向的归一化均保留范数梯度。`--no-lora` 只执行冻结阶段，和 `--quick` 可以组合使用。

```bash
# 小规模训练检查（真实骨干；本机 10 步约 204 s）
.research/rt-env/Scripts/python.exe -m d2d_inkling train --quick --steps 6 --batch 1 \
    --out results/inkling/runs/quick-real

# 完整训练（160 张训练地图；本机单步约 30–40 s，整套需数小时）
.research/rt-env/Scripts/python.exe -m d2d_inkling train --out results/inkling/runs/main

# 开发集配置对比
.research/rt-env/Scripts/python.exe -m d2d_inkling train --history-k 1 --out results/inkling/runs/k1
.research/rt-env/Scripts/python.exe -m d2d_inkling train --history-k 8 --out results/inkling/runs/k8
.research/rt-env/Scripts/python.exe -m d2d_inkling train --price-mode fixed --out results/inkling/runs/price-fixed
.research/rt-env/Scripts/python.exe -m d2d_inkling train --price-mode identity --out results/inkling/runs/price-identity
.research/rt-env/Scripts/python.exe -m d2d_inkling train --no-lora --out results/inkling/runs/frozen
```

归一化梯度修复前的小规模检查（results/inkling/runs/quick-real（`results/inkling/runs/quick-real`））：
标准统计拟合 312 帧 1.7 s；stage1 6 步 WSR 从 14.40 → 3.19 bit/s/Hz、梯度范数（裁剪前）
3932 → 57.8、条件数 1.09–1.28、回退 0；QLoRA 挂载 16 个适配器后 stage2 4 步 WSR 3.73；
总耗时 203.9 s。开发子集（8 帧）WSR 4.17 → 4.85。

每个 checkpoint 记录基座修订、配置、任务模块、适配器、标准化统计与随机种子；
`checkpoint-*.pt` 约 14–15 MB（不含冻结骨干）。

## 3. 评分

评分假定每个发送帧的波束都按时交付，报告标记为 `delivery_assumption: ideal`。
复用 `d2d_beamforming.metrics.score_physical` 对全部发送帧评分，先求轨迹均值，再对地图等权平均。
波束记录包含地图、轨迹、决策帧、发送帧与复数 W。`--batch-size` 可提高评分吞吐。
默认关闭计时。显式传入正整数 `--latency-frames N` 会另行报告前 N 帧的 batch=1 时延，所有帧仍计入 WSR。

```bash
# 开发面板（8 张地图，f=25..63，624 帧）；本机约 12 分钟
.research/rt-env/Scripts/python.exe -m d2d_inkling score --panel dev \
    --checkpoint results/inkling/runs/quick-real/checkpoint-stage2-qlora.pt \
    --batch-size 16 --out results/inkling/score/dev-ideal --write-summary

# 配置锁定后才允许触碰 12 张留出地图（f=25..143）
.research/rt-env/Scripts/python.exe -m d2d_inkling score --panel holdout --release-holdout \
    --checkpoint <ckpt> --batch-size 16 --write-summary
```

修复前归档的开发面板实测（score-dev.json（`results/inkling/score/quick-real/score-dev.json`），
10 步冒烟 checkpoint，**非收敛结果**）：624 帧、8 地图、**WSR 4.033 bit/s/Hz**；回退 0；
batch=1 时延 p50 1,454 ms / p95 2,968 ms / p99 3,597 ms（8 帧子集），12 ms 帧预算下按时率 0%。
波束记录 `beam-records-dev.npz` 含逐帧 map/route/decision/send/wsr/latency/fallback 与复数 W。

## 4. 验收自检

```bash
.research/rt-env/Scripts/python.exe -m unittest discover -s tests -v
```

覆盖：修改未来真值 h 或未送达导频不影响确定性 W；联合重编号 Rx/Tx 后逆置换一致（含窗口不足、
完全缺测、等权重、真对称代表波束）；逐 Tx 功率、输出形状、复数 dtype、发射轴序与发送帧索引；
可微 WSR 与物理评分器对拍；tokenizer/求解头/LoRA 梯度；保存再加载一致；基线复算 26.4878698473。

## 5. 性能与已知限制

- **反量化吞吐是时延瓶颈**：完整骨干前向需把 24 层的专家权重反量化一次（约 48 次 bnb 调用），
  本机实测 batch=1 前向 1.5–7.3 s（GPU 时钟状态差异导致波动），远高于 12 ms 帧预算。
  批量评分可摊薄（`--batch-size 16` 时 624 帧约 12 分钟），训练单步约 30–40 s。
- 部署级时延需要更快的 4-bit 反量化/融合内核（如 Triton 融合 MoE），本仓库未实现；
  因此按时 WSR 与实测时延分别报告，未把批量评分吞吐伪装成逐帧时延。
- 早期 10 步检查点保留为入口验证。三个骨干的 seed 0 短训练检查点已在开发集全部 624 帧独立复算，正式的跨方法留出比较仍待锁定模型配置。开发集成绩（`results/REPORT.md`）
