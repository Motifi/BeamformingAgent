# 用 Sionna RT Studio 生成移动 D2D 数据

轨迹生成使用单独安装的 Sionna RT Studio 后端。默认在相邻的 `Sionna-RT-Studio` 目录查找。现有 348 条轨迹记录的 Studio 修订均为 `81886a21427d7355b5c1fd3c792d92a3320204e1`。物理信道由射线追踪生成，异步导频、反馈时钟和速率权重由实验生成器叠加。[固定实验口径](simulation.md)

## 数据放在哪里

| 相对数据根目录的位置 | 用途 |
|---|---|
| `corpus/` | 已登记的 320 条训练轨迹与 16 条开发轨迹 |
| `holdout/` | 12 条留出轨迹及对应的冻结后验、WMMSE 波束 |
| `generated/` | 新的 Studio 实验轨迹，独立于已登记数据划分 |

正常训练、开发评分及正式复算读取相同的数据根目录。可用 `BEAMFORMING_DATA_ROOT` 指定绝对路径，也可以在 `.research/data-root.txt` 保存本地配置。协议中保留相对文件名和原始哈希。Studio 自身使用环境变量 `SRTS_RUNS_DIR` 选择 CSI 运行历史目录，新启动的进程读取该设置。手动导出的 ZIP 由保存对话框选址。[数据目录选择](../data/README.md)

## 从场景到一次训练样本

1. 同一场景、同一物理时刻放置八对收发机。Tx `j` 服务 Rx `j`，同时保留它到其他七个 Rx 的信道。Studio 原生静态接口可一次求解整张链路矩阵；原生轨迹接口每次支持一个移动 Rx，最多 100 个位置。可按时刻移动全部设备，或在静态几何中分块计算多个时刻的八个 Rx。Studio CSI 请求与导出（`Sionna-RT-Studio/backend/csi_runs.py`） · 多设备射线追踪（`Sionna-RT-Studio/backend/solver.py`）
2. 采用 3.5 GHz 载波，在零基带频偏处取未经预编码、未经增益归一化的复数频响，保留绝对传播时延。以单 Rx 端口和四个 Tx 端口组成 `h[帧, Rx, Tx, Tx端口]`。每台 Tx 的 0.1 mW 在物理波束上施加一次。原随机地图生成器使用水平四阵元、垂直单极化、半波长间距、各向同性方向图和向东的阵列朝向。
3. 每条链路独立配置导频复噪声方差、1–3 帧的采样周期和 1–6 帧的反馈延迟。帧间隔 12 ms。供模型决策时，仅让它读取满足采样周期且 `s + delay <= f - 1` 的导频；真实 `h[f]` 用于训练标签与评分。接收机热噪声按 290 K、1 MHz 和 7 dB 噪声系数计算，存档中的 `pilot_variance` 描述另一项量，即每个复导频端口的观测误差方差。[模型的因果读取入口](../d2d_inkling/data.py)

原随机地图生成代码可追溯到本机历史 Git 对象 `a44491bb1c561cfa37649b818e6e4c1eecaa88cc`。重新追踪开发图 2000 的路线 0，一次复算中原档 21 个字段有 18 个逐值一致，包括 Tx/Rx 轨迹、导频周期、延迟、权重和 LOS。复信道、带噪导频和路径计数出现差异，单个复系数的最大绝对偏差约为 `4.34e-5`。固定原始 `h`、仅重建导频时，这条路线的全部 16,384 个复数导频值逐元素一致。新批量入口覆盖历史随机建筑流程；固定留出还包含规则街区，正式对照继续使用已登记文件。[随机地图生成器](../scripts/generate_studio_corpus.py)

### 相邻快照与可预测性核查

已登记的随机建筑开发轨迹采用固定 Tx、匀速 Rx 与静态材料，在同一场景的连续位置上分块寻找直达和最多两次镜面反射的路径。真实信道来自各路径与天线端口的复数系数相干叠加。零基带频偏仍包含载波传播相位 `−2π f_c τ`。生成器每个几何位置取单时刻 CFR；Sionna 在显式请求多个时间步时才推进逐径多普勒。固定射线种子主要控制候选路径采样，GPU 重追仍可能在个别位置产生数值差异。导频观测噪声在得到真实信道后另行加入。[已登记生成流程的重建](../scripts/generate_studio_corpus.py) · Studio 路径求解（`Sionna-RT-Studio/backend/solver.py`） · [Sionna 路径时间演化](https://nvlabs.github.io/sionna/rt/api/paths.html)

在同步协议全部 624 个开发发送帧上，仅从过去四个快照为每条链路估计一个公共相位步长并外推，干扰链路复 CSI 的归一化均方误差由直接沿用上一帧的 1.563 降到 0.067，两者的空间矩阵 `hᴴh` 相同。相邻非零干扰链路四端口总增益的变化绝对值中位数为 0.195 dB，方向平方重合度中位数为 0.994。总增益含多径干涉，不能作为大尺度路径损耗的单独估计。原始匀速轨迹用前两个精确位置外推下一位置，误差为浮点舍入量级。预测规则、误差定义与复算结果（`results/simulation/csi-temporal-predictability.json`）

## 生成与存储规模

生成多张不同地图用 `generate_studio_corpus`。地图编号决定建筑几何，路线编号参与生成收发机位置和速度。场景包含 8–16 栋随机建筑，Rx 沿无几何碰撞的直线移动。射线求解每个 Tx 使用 60,000 个样本，种子 2718，最大交互深度为 2。下例生成两张图、每图两条路线。若某图的部分路线已经写好，可以用 `--first-route` 从下一个编号继续。

```powershell
.\.research\rt-env\Scripts\python.exe -m scripts.generate_studio_corpus --start 33000 --maps 2 --routes 2 --frames 144
```

内置转角场景适合检验遮挡切换。该场景几何固定，仅修改地图编号不会产生新的建筑布局。使用自定义 Studio 项目时，提供按相同设备顺序排列的八台 Tx、八台 Rx，以及包含 `time[T]`（秒）和 `rx[T,8,3]`（东、北、上，单位米）的轨迹 JSON。可选 `tx` 表示固定或逐帧发射机位置。每条结果均记录场景、坐标、求解配置、版本和随机种子。[自定义轨迹生成器](../scripts/generate_studio_route.py)

```powershell
.\.research\rt-env\Scripts\python.exe scripts/generate_studio_route.py --frames 144 --map-id 31000
.\.research\rt-env\Scripts\python.exe scripts/generate_studio_route.py --project scene.json --trajectory route.json --map-id 31001
```

两个主要张量 `h` 与 `pilot_obs` 每帧共需 4,096 字节，100 万帧约 3.81 GiB（未压缩，另计位置、时钟及元数据）。生成器按轨迹分别保存文件。帧数取决于想观察的运动时长，例如 144 帧覆盖首末相隔 1.716 秒。Studio 在移动路径的各位置独立追踪几何快照；固定障碍物与移动接收机足以产生 LOS 切换，路径编号在相邻快照间可能变化。研究动态车辆遮挡或连续多普勒时，需要另建对应的运动场景并验证相位连续性。Studio 导出时间语义（`Sionna-RT-Studio/backend/csi_runs.py`）

## 已生成的验证样本

以下文件均在 RTX 5070 Ti、Sionna RT 2.2.0、Mitsuba 3.9.1 上生成。复核使用同一训练接口打包已送达的导频，对所有指定发送帧做实际物理评分。样本未加入 `protocol/splits.json`。

| 相对 `generated/` 的路径 | 场景 | 已验证帧 | 评分窗口内直达链路 LOS 切换 |
|---|---|---|---|
| `map-30001-route-0.npz` | 固定障碍物边缘，原实验 4×1 阵列 | 144 帧，评分 25–143 | 第 0 对收发机在第 44 至 45 帧之间切换 |
| `random-buildings/map-32000-route-0.npz` | 历史随机建筑生成规则，4×1 阵列 | 64 帧，评分 25–63 | 0 次 |

早期验证的 2×2 阵列样本单独保存在 `diagnostics-2x2/map-30000-route-0.npz`。比较导频老化或遮挡切换时，固定阵列以及导频、反馈和评分设置，可直接比较同一路线的不同发送时刻。
