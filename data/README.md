# 本地数据

原始 CSI、波束和后验保存在实验档案中。公开仓库包含协议描述和汇总结果，可直接运行合成示例。复算登记面板需要使用对应的原始文件。

把环境变量 `BEAMFORMING_DATA_ROOT` 设为数据根目录的绝对路径。加载器也支持根目录相对的本地配置文件 `.research/data-root.txt`。两个配置均缺省时，默认使用本目录。

```text
<data-root>/
├── corpus/
│   └── map-<id>-route-<id>.npz
└── holdout/
    ├── routes/
    ├── beams/
    └── wmmse-posterior/
```

训练、开发和已评估留出轨迹的文件名及哈希见 [protocol/splits.json](../protocol/splits.json)。用于当前版本未来独立检验的留出档案另行封存。

登记研究的轴顺序为 `[frame, Rx, Tx, port]`。预测输入为从旧到新的 `H[f-K:f]`，输出为物理波束 `W[f, Tx, port]`。接收功率按 `abs(H @ W)²` 计算，单个 Tx 的波束平方范数为 `0.0001 W`。
