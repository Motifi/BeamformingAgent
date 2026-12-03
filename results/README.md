# 研究结果

| 结果 | 证据 |
|---|---|
| 干扰零陷版本，624 帧开发集 | [完整统计与逐种子结果](optimization-v4/audit/main-audit.json) |
| 单链路方向修正版，624 帧开发集 | [种子 0](optimization-v4/nulls/full-local/seed-0/summary.json) · [种子 1](optimization-v4/nulls/full-local/seed-1/summary.json) · [种子 2](optimization-v4/nulls/full-local/seed-2/summary.json) |
| 七起点强因果 WMMSE，624 帧开发集 | [种子 0](optimization-v4/motion/seed-0/wmmse/local/summary.json) · [种子 1](optimization-v4/motion/seed-1/wmmse/local/summary.json) · [种子 2](optimization-v4/motion/seed-2/wmmse/local/summary.json) |
| 上一版，12 图、1,428 帧独立留出 | [正式结果](optimization-v2/RESULTS.md) · [统计记录](optimization-v2/confirmation/result.json) |
| 只读上一帧与同帧 CSI 的 WMMSE 参照 | [同步协议诊断](simulation/sync-reference-dev.json) |
| 因果 WMMSE 的历史长度收益 | [历史长度与相关度分组](optimization-v3/history-regimes.md) |
| 等训练步数的模型历史长度对照 | [配对结果](optimization-v2/history-paired.md) · [历史长度曲线](optimization-v2/history-development.png) |
| 干扰方向与链路幅度对波束选择的影响 | [事后信息替换](optimization-v3/oracle-components/README.md) |

结果文件中的 `source_sha256` 等字段用于核验本地实验档案。详细复算步骤使用原始 CSI、检查点和对应中间产物。[当前方法的复算说明](../docs/optimization-v4.md)
