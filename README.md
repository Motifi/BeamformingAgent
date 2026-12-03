# 移动 D2D 网络中的预测波束赋形

从发送前的完整复数信道状态信息（CSI）预测下一帧的波束。每个时刻有 8 对收发机，每个发射机使用 4 个端口和 0.1 mW。最新 CSI 到发送时刻相隔 12 ms。算法根据强交叉链路的复数泄漏生成逐发射机候选方向，再按全网加权和速率（WSR）联合选束。

## 主要结果

下表使用同一批 8 张开发地图、16 条路线和 624 个发送帧。模型结果先在路线内对帧平均，再依次平均路线、种子和地图。WSR 按理想交付计分，当前硬件的 batch 1 延迟单列。

| 方法 | 可用 CSI | 真实 WSR（bit/s/Hz） |
|---|---|---:|
| 上一帧 WMMSE 直接沿用 | $H[f-1]$ | 25.785 |
| 强因果 WMMSE，重新选择已求解的因果起点 | 前 24 帧 | 45.216 |
| 干扰零陷生成与联合选束，独立复核版本 | 前 24 帧 | 45.228 |
| 干扰零陷生成与联合选束，加入单链路方向修正 | 前 24 帧 | **45.232** |
| 同帧 WMMSE，离线参照 | 真实 $H[f]$ | 47.831 |

加入方向修正的版本相对表中强因果 WMMSE 提高 **0.035%**，整图配对差的 95% 区间为 **[−0.038, +0.061] bit/s/Hz**。更早锁定的算法在 12 张独立留出地图上为 **49.312 对 49.193 bit/s/Hz**，相对提高 **0.24%**，配对区间跨零。预登记的 3% 目标尚未达到。[结果、历史曲线与机制实验](results/README.md)

## 快速运行

在仓库根目录使用 Python 3.12。下面的示例用合成复数 CSI，运行真实的候选方向生成与物理评分，所需依赖只有 NumPy。

```bash
python -m pip install -r requirements.txt
python -m scripts.demo_beamforming
python -m unittest -v tests.test_sync_csi tests.test_variable_sync_csi tests.test_simulation tests.test_data_root
```

复算论文数据需要取得登记的信道档案和对应实验检查点。将 `BEAMFORMING_DATA_ROOT` 设为数据根目录的绝对路径，再从仓库根目录运行 `python -m d2d_beamforming sync-audit`。依赖文件 `requirements-research.txt` 覆盖 CPU 求解与作图，`requirements-gpu.txt` 覆盖模型实验。Git 仓库提供协议、代码和精选结果汇总。[本地数据布局](data/README.md) · [当前方法的复算命令](docs/optimization-v4.md)

## 仓库结构

| 目录 | 内容 |
|---|---|
| [d2d_beamforming](d2d_beamforming) | 复数 CSI 读取、物理评分与 WMMSE |
| [d2d_history](d2d_history) | 可变历史协议、开发集训练与配对评估 |
| [d2d_opt](d2d_opt) | 预测后验、结构化波束求解与干扰零陷实验 |
| [d2d_inkling](d2d_inkling) | 数值 tokenizer、预训练骨干及共享求解模块 |
| [protocol](protocol) | 数据划分、因果输入协议与统计配置 |
| [results](results) | 逐图统计、历史曲线和复算收据 |
