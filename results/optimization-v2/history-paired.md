# 相同训练预算下，延长 CSI 历史能增加多少真实 WSR？

在 624 个共同开发发送帧上，原生结构化求解头从 K1 的 26.13568 提高到 K24 的 43.09825，增加 **16.96258 bit/s/Hz**，八张地图的配对 95% 区间为 **[15.41625, 18.25273]**。该轮只在种子 0 上拥有五个齐全的 K。前八帧贡献最大；K8 到 K16 的三个共同种子都提高，但地图区间跨零；继续到 K24，在此训练方案下反而下降。开发选择表（`results/optimization-v2/dev-review.json`）

## 同一原生求解头的开发曲线

每项均从冻结的 LFM2.5-230M 和新任务参数开始。AdamW 学习率 0.0003，512 步，每步 8 帧，训练时做 2 次求解更新，开发用相同的 6 起点和 12 次更新。每个 K 都有 4,096 个不同训练帧，占 12,480 个发送帧的 32.82%，覆盖 160 图、320 路线。种子 0 五个配置的训练抽样指纹均为 `bc8305721bfbf75454020ce3ea0d5dd88ddb33c0bdc03e44031d2e57c4fcaa0c`。训练配置（`results/optimization-v2/learned/hidden-length-t512-k1/seed-0/config.json`） · 训练覆盖（`results/optimization-v2/learned/hidden-length-t512-k1/seed-0/coverage.json`）

数字来自最终发送波束与真实 H[f]，聚合顺序为帧、路线、地图。两列区间均对同一批八张图上的 WSR 差做 50,000 次整图重抽样，使用登记的 PCG64 种子 20261203，取 2.5 和 97.5 百分位。开发区间只反映地图差异。训练秒数为各次运行实测，排除开发评分。所有 WSR 及其差的单位均为 bit/s/Hz。[配对统计实现](../../d2d_history/statistics.py)

| 历史 | 逐帧 WSR | 各路线首束复用 WSR | 相对 K1 的增量 [95% 区间] | 相对上一个 K 的增量 [95% 区间] | 训练秒数 |
|---:|---:|---:|---:|---:|---:|
| 1（`results/optimization-v2/learned/hidden-length-t512-k1/seed-0/metrics.json`） | 26.13568 | 18.16140 | 基准 | — | 45.25 |
| 4（`results/optimization-v2/learned/hidden-length-t512-k4/seed-0/metrics.json`） | 39.90837 | 17.81063 | +13.77269 [12.23087, 15.11306] | +13.77269 [12.23087, 15.11306] | 49.58 |
| 8（`results/optimization-v2/learned/hidden-fb-risk-t512/seed-0/metrics.json`） | 42.99300 | 17.48967 | +16.85732 [15.64381, 17.97374] | +3.08463 [2.49855, 3.80810] | 48.21 |
| 16（`results/optimization-v2/learned/hidden-length-t512-k16/seed-0/metrics.json`） | 43.43181 | 17.47411 | +17.29613 [15.74252, 18.57960] | +0.43881 [−0.21902, 1.09790] | 104.17 |
| 24（`results/optimization-v2/learned/hidden-length-t512-k24/seed-0/metrics.json`） | 43.09825 | 17.82173 | +16.96258 [15.41625, 18.25273] | −0.33356 [−0.45147, −0.20035] | 65.30 |

这里估计的是同一模型族在各自所准许窗口上的完整收益。数值 tokenizer 保留全部 K 帧，历史特征宽度随 K 增长；因果外推阶数和训练误差表也按 K 登记。K1 把最新观测作为预测。主表五种长度共用相同的训练样本与原生选束规则，计算量随 K 改变。最终 44.45666 的 K24 模型另有多时标外推、隐式梯度、1,024 步训练及速率排序器，开发档案中尚缺一套完全匹配该配置的 K1 实验。历史字典（`results/optimization-v2/learned/hidden-length-t512-k24/seed-0/learned_spec.py`） · [最终 K24 复现](../../docs/optimization-v2.md#最终-k24-训练评分与实际成本)

| 地图 | 2000 | 2001 | 2004 | 2006 | 2100 | 2101 | 2104 | 2106 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K24 − K1，种子 0 | +12.57946 | +19.26979 | +16.43073 | +15.26362 | +16.83769 | +18.13638 | +18.71895 | +18.46400 |

K8 与 K16 有三个独立检查点可逐种子配对。种子 0、1、2 的 K16−K8 分别为 **+0.43881、+0.26535、+0.45700**。先在每张图内均种子再整图重抽样，得到 **+0.38706 [−0.26689, 1.03592]**。种子 0 的 K24−K16 区间只适用于这一初始化。K8 三种子（`results/optimization-v2/learned/hidden-fb-risk-t512`） · K16 三种子（`results/optimization-v2/learned/hidden-length-t512-k16`）

## 较早的五长度三种子复核

开发归档另有两组五个 K 均具备种子 0、1、2 的冻结骨干实验。各组均用 512 步、batch 16、8,192 次抽样、相同的种子内训练顺序。常规数值编码的 K1/4/8/16/24 分数依次为 15.85827、15.71584、15.52372、15.63886、15.33859，K24−K1 为 **−0.51967 [−1.15444, 0.07334]**。增加 AR 编码后的五个分数依次为 15.70847、16.63570、16.64970、16.09223、15.79825，端点差为 **+0.08978 [−0.33935, 0.50025]**。各组均在同一 624 帧独立重算并先图内平均种子。更长的输入在这两种早期结构上都未产生可区分于零的端点提升。原始基线训练（`results/history-v1/model/k01-frozen-aux0-s512-b16/seed-0/config.json`） · AR 编码训练（`results/history-v1/model/k01-ar-frozen-aux0-s512-b16/seed-0/config.json`）

## 从真实开发 CSI 复算

在项目根目录用 PowerShell 执行。脚本核对每个帧标识、发送功率与归档的逐帧 WSR，从原始开发 CSI 重算上表的两个区间。末两行复算跨种子 K16−K8。

```powershell
@'
from pathlib import Path
import numpy as np
from d2d_beamforming.metrics import score_physical
from d2d_history.baseline import aggregate
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps

dev = load_routes("dev")
keys = np.array([(r.map_id, r.route_id, f) for r in dev for f in r.frames])
h = np.concatenate([r.h[r.frames] for r in dev])
weights = np.concatenate([np.tile(r.weights, (len(r.frames), 1)) for r in dev])
noise = np.concatenate([np.full(len(r.frames), r.noise_w) for r in dev])
root = Path("results/optimization-v2/learned")
names = {1: "hidden-length-t512-k1", 4: "hidden-length-t512-k4", 8: "hidden-fb-risk-t512",
         16: "hidden-length-t512-k16", 24: "hidden-length-t512-k24"}
def rescore(folder):
    with np.load(folder / "frames.npz") as z:
        np.testing.assert_array_equal(np.column_stack([z[k] for k in ("map_id","route","send_frame")]), keys)
        _, wsr, _ = score_physical(h, z["beam"], weights, noise)
        np.testing.assert_allclose(wsr, z["wsr"], rtol=0, atol=1e-10)
        return aggregate(keys[:,0], keys[:,1], wsr)["map_wsr"]
maps = {k: {int(p.name.split("-")[-1]): rescore(p) for p in (root / name).glob("seed-*")}
        for k, name in names.items()}
previous = 1
for k in names:
    for ref in (1, previous):
        st = paired_maps([maps[k][0]], maps[ref][0])
        print(k, ref, st["model"], st["difference"], st["ci95"])
    previous = k
baseline = {m: np.mean([maps[8][s][m] for s in (0,1,2)]) for m in maps[8][0]}
print(paired_maps([maps[16][s] for s in (0,1,2)], baseline))
'@ | .\.research\rt-env\Scripts\python.exe -
```
