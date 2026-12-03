# 复算 WMMSE

在仓库根目录使用 Python 3.11 或更高版本，固定实验环境使用 Python 3.12、NumPy 2.2.6 和 PyTorch 2.9.1。

训练、开发和固定留出的地图、帧、可用信息与交付假设见[统一仿真口径](simulation.md)。

## 从原始波束评分

```bash
python -m pip install -r requirements.txt
python -m d2d_beamforming
python -m d2d_beamforming score --write-results
```

评分器核对地图、文件哈希、帧序、导频到达时钟、逐 Tx 发射功率及逐接收机速率。第二个评分命令把复算结果写到 results/wmmse（`results/wmmse`）。12 张地图分别取连续 119 帧长时平均，再对地图等权平均。

## 从冻结后验求解

WMMSE 使用每条链路的复数条件均值及误差协方差。该后验原先由学习型因果信道预测器及方向校正器根据已到达的导频生成。仓库保留固定评测面板全部 1,428 帧的后验数值和来源摘要。由此可以在 CPU 上独立运行 WMMSE。这个分数对应这套后验及 12 张固定地图。对新的地图，需要另外提供该地图的因果后验。[后验与波束登记](../protocol/wmmse.json)

```bash
python -m pip install torch==2.9.1
python -m d2d_beamforming solve --map 9940 --frame 25
```

省略 `--frame` 可重算一整张地图。省略 `--map` 时覆盖全部 12 张地图。求解使用 1,024 个确定性条件样本、两个基于信道均值的初值和六个随机初值，对每个发送帧单独判断收敛。连续三次更新的所有初值目标变化均小于 $10^{-7}$ 时结束，迭代上限为 960。解出波束后才读真实发送信道并核对 WSR。在已有复现机上也可运行 `.\scripts\paper.ps1 score` 或 `.\scripts\paper.ps1 solve --map 9940 --frame 25`。

原始轨迹中的 `h` 与 `pilot_obs` 均为复数行向量，轴序为 `[frame, rx, tx, port]`。决策帧为 `f-1`，每条链路可用的导频同时满足其采样周期和反馈延迟。后验均值以 $\sqrt{P/\sigma^2}$ 归一化，协方差采用复数行信道约定。求解器返回的物理波束单位为 $\sqrt{\mathrm W}$。[原始数据划分](../protocol/splits.json)

## 后续模型的基础资源

本机 Python 环境位于 `.research/rt-env/`。额外的 CUDA Python 包位于 `.research/runtime/packages/` 和 `.research/runtime/triton-packages/`。[本机 GPU 依赖版本](../requirements-gpu.txt)

### 从固定版本恢复旧预训练权重

旧模型的已存波束可以直接重评分。若要重跑它们的推理或训练，在项目根目录执行相应命令。Inkling 下载脚本逐个核验分片的 SHA-256。

```powershell
.\.research\rt-env\Scripts\python.exe scripts/inkling_weights.py
hf download marin-community/delphi-3e20-273Mparams-223Btokens model.safetensors --revision ed94c48deb1d5db5a5cfe55e95abb9fccbdfcbe0 --local-dir .research/pretrained/delphi-273m
hf download allenai/olmicro-275m-base model.safetensors --revision 04437a6ce781aa9fbd3063f74d372cf7e1999c06 --local-dir .research/pretrained/olmicro-275m
```
