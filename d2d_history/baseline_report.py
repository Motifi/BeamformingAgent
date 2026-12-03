"""Re-score frozen development WMMSE beams on the original registered CSI."""
import argparse
import json

from .baseline import OUT, ROOT, TX_POWER, PROTOCOL_ID, aggregate, digest, load_routes, write_json
from .statistics import paired_maps
from .baseline_predictor import predictor_error
from d2d_beamforming.metrics import score_physical
import numpy as np


def report(ks):
    dev = load_routes("dev")
    rows = []
    source = json.loads((ROOT/"results/simulation/sync-reference-dev.json").read_bytes())
    stale_wsr = source["methods"]["previous_snapshot_wmmse"]["mean_wsr_bit_s_hz"]
    for k in ks:
        folder = OUT/f"k{k}"
        summary = json.loads((folder/"summary.json").read_bytes())
        if "common_256_draw_conditional_objective_change" not in summary.get("convergence_check",{}):
            raise ValueError("Refined study is incomplete")
        if (summary["posterior_sha256"] != digest(folder/"dev-posterior.npz") or
                summary["beam_sha256"] != digest(folder/"dev-beams.npz") or
                summary["calibration_sha256"] != digest(folder/"calibration.npz")):
            raise ValueError("Frozen artifact digest mismatch")
        with np.load(folder/"dev-beams.npz",allow_pickle=False) as archive:
            if archive["protocol_id"] != PROTOCOL_ID:
                raise ValueError("Wrong beam protocol")
            ids = np.stack([archive[key] for key in ("map_id","route","frame")],axis=1)
            beams = archive["beam"]
            prior = archive["wsr"]
        expected = [(r.map_id,r.route_id,int(f)) for r in dev for f in r.frames]
        np.testing.assert_array_equal(ids, expected)
        with np.load(folder/"dev-posterior.npz",allow_pickle=False) as frozen:
            np.testing.assert_array_equal(np.stack([frozen[key] for key in ("map_id","route","frame")],axis=1),ids)
            center = frozen["mean"]
        rates,first,errors = [],[],[]
        for r in dev:
            mask = (ids[:,0] == r.map_id) & (ids[:,1] == r.route_id)
            w = beams[mask]
            h = r.h[r.frames]
            rates.append(score_physical(h,w,r.weights,r.noise_w)[1])
            first.append(score_physical(h,np.broadcast_to(w[:1],w.shape),r.weights,r.noise_w)[1])
            errors.append(predictor_error(center[mask],h.astype(np.complex128)))
        rates = np.concatenate(rates)
        first = np.concatenate(first)
        errors = np.concatenate(errors)
        forecasts = {key:aggregate(ids[:,0],ids[:,1],errors[:,j])["mean_wsr_bit_s_hz"]
                     for j,key in enumerate(("complex_nmse","gram_nmse","cross_direction_loss"))}
        np.testing.assert_allclose(prior,rates,rtol=1e-11,atol=1e-11)
        recomputed = aggregate(ids[:,0],ids[:,1],rates)
        np.testing.assert_allclose(summary["mean_wsr_bit_s_hz"],recomputed["mean_wsr_bit_s_hz"],rtol=1e-13)
        coarse = json.loads((folder/"screened/summary.json").read_bytes())
        # The public table must retain the strongest complete development
        # competitor, including the previously verified deterministic K=1 arm.
        if recomputed["mean_wsr_bit_s_hz"] < max(stale_wsr,coarse["mean_wsr_bit_s_hz"]):
            raise ValueError(f"K{k} refined WMMSE lost to a complete earlier candidate")
        timing_file = folder/"latency.json"
        timing = json.loads(timing_file.read_bytes()) if timing_file.exists() else None
        if timing:
            with np.load(folder/"latency.npz",allow_pickle=False) as trace:
                keys = np.stack([trace[key] for key in ("map_id","route","frame")],axis=1)
                timed_beams = trace["beam"]
                if len(timed_beams) != timing["samples"] or trace["protocol_id"] != PROTOCOL_ID:
                    raise ValueError("Inconsistent batch-one timing records")
            verified = []
            frame_set = timing["send_frames_per_route"]
            np.testing.assert_array_equal(keys, [(r.map_id,r.route_id,f) for r in dev for f in frame_set])
            for r in dev:
                mask = (keys[:,0] == r.map_id) & (keys[:,1] == r.route_id)
                verified.append(score_physical(r.h[keys[mask,2]],timed_beams[mask],r.weights,r.noise_w)[1])
            lookup = dict(zip(map(tuple,ids),rates,strict=True))
            reference = np.array([lookup[tuple(key)] for key in keys])
            timed_diff = np.concatenate(verified)-reference
            timing["max_abs_true_wsr_error_vs_panel"] = float(np.max(abs(timed_diff)))
            timing["mean_abs_true_wsr_error_vs_panel"] = float(np.mean(abs(timed_diff)))
            timing["mean_true_wsr_change_vs_panel"] = float(np.mean(timed_diff))
        rows.append(dict(k=k,**recomputed,first_beam=aggregate(ids[:,0],ids[:,1],first),
                         prediction_errors=forecasts,previous_wsr=coarse["mean_wsr_bit_s_hz"],order=summary["order"],
                         ridge=summary["ridge"],inflation=summary["covariance_inflation"],
                         latency=timing,
                         frame_count=len(rates),power_max_abs_error_w=float(np.max(abs((abs(beams)**2).sum(-1)-TX_POWER))),
                         convergence=summary["convergence_check"],budget=summary["budget"],
                         baseline_wall_seconds=summary["wall_seconds"]+coarse["wall_seconds"]))
    base = rows[0]["map_wsr"]
    for row in rows:
        row["paired_vs_k1"] = paired_maps([row["map_wsr"]],base)
    by_k = {row["k"]:row for row in rows}
    check = paired_maps([by_k[16]["map_wsr"]],by_k[8]["map_wsr"])
    best = max(rows,key=lambda z:z["mean_wsr_bit_s_hz"])
    sources = ["protocol/history-csi-v1.json","protocol/history-study-v1.json",
               "d2d_history/data.py","d2d_history/baseline_predictor.py","d2d_history/baseline_solver.py",
               "d2d_history/baseline.py","d2d_history/baseline_refine.py","d2d_beamforming/metrics.py"]
    return dict(protocol_id=PROTOCOL_ID,raw_split="dev",source_files_sha256={name:digest(ROOT/name) for name in sources},
                qmc_seed=48217,random_starts_seed=1719,previous_deterministic_k1=stale_wsr,
                models=rows,best_k=best["k"],best_wsr=best["mean_wsr_bit_s_hz"],
                k16_minus_k8=check,k24_trigger_by_wmmse=check["ci95"][0]>0,
                k24_minus_k16=(paired_maps([by_k[24]["map_wsr"]],by_k[16]["map_wsr"]) if 24 in by_k else None))


def write_report(doc):
    rows = doc["models"]
    change = doc["k16_minus_k8"]
    lines = [
        "# 同历史强因果 WMMSE 开发实验",
        "",
        f"协议 `{PROTOCOL_ID}`。在 8 图、16 条路线的同一批 624 个发送帧上，"
        f"各历史长度中最高长时平均真实 WSR 为 **{doc['best_wsr']:.4f} bit/s/Hz**（K={doc['best_k']}）。"
        "每条路线先平均全部 39 个发送帧，再依次对路线和地图等权平均。",
        "",
        "| K | 复 AR 阶数 | 方差倍率 | 首轮 WSR | 最终 WSR | 复用路线首束 | 相对 K1 配对差 [95% CI] | 累计墙钟秒¹ |",
        "|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        diff = row["paired_vs_k1"]
        lines.append(f"| {row['k']} | {row['order']} | {row['inflation']:.5f} | {row['previous_wsr']:.4f} | "
                     f"{row['mean_wsr_bit_s_hz']:.4f} | {row['first_beam']['mean_wsr_bit_s_hz']:.4f} | "
                     f"{diff['difference']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}] | {row['baseline_wall_seconds']:.1f} |")
    if doc["k24_minus_k16"]:
        longer = doc["k24_minus_k16"]
        lines.extend(["",f"K24 相对 K16 又增加 {longer['difference']:+.4f} bit/s/Hz "
                         f"（{longer['gain_pct']:+.2f}%），配对区间为 [{longer['ci95'][0]:+.4f}, {longer['ci95'][1]:+.4f}]。"])
    lines.extend([
        "",
        "¹ 每个 K 为单线程 CPU 任务。时间包含训练统计拟合、开发筛选、最终求解和加预算复核。各 K 任务有并行重叠。",
        "",
        f"K16 相对 K8 的配对差为 {change['difference']:+.4f}，开发图整图重抽样 95% 区间 "
        f"[{change['ci95'][0]:+.4f}, {change['ci95'][1]:+.4f}]。上一完整快照直接求解的既有 8 起点、960 步参考为 "
        f"{doc['previous_deterministic_k1']:.4f}。以上区间用于开发决策。逐路线及逐图数据见 [summary.json](summary.json)。",
        "",
        "## 因果后验",
        "",
        "H 的轴为时间、Rx、Tx、端口。决策帧 f−1 可用的完整复数行信道按从旧到新排列。"
        "每条链路在最近 K 帧内拟合复数自回归系数，四端口共用系数。预测幅度以窗口最大行范数的两倍为上限。"
        "K1 的预测中心为最新快照。预测阶段只接收窗口、接收机权重和噪声功率。"
        "各 Tx 的四端口波束平方范数为 0.1 mW，发射时刻 f 以 |hW|² 计算物理功率。",
        "",
        "训练排序在 160 图、320 路线中每路固定取 4 帧，共 1,280 帧，以非零干扰链路方向误差筛选 AR 阶数和岭系数。"
        "保留的模型在全部 12,480 个训练帧上估计残差协方差。先将监督行的公共相位对齐到预测行，"
        "再消去最新快照的端口相位坡度。使用相邻端口相干度得到五组，直达与干扰链路各自拟合一套。"
        "按历史行功率归一化残差，范数截到 2，估计每组复数 4×4 协方差。推理时恢复功率和相位坡度。"
        "物理行协方差采用 E[conj(eᵢ)eⱼ] 约定。协方差用于每链路边缘分布，条件抽样假设各链路误差独立。",
        "",
        "| K | 预测中心复数 NMSE | 四端口空间矩阵 NMSE | 非零干扰行方向损失 |",
        "|---:|---:|---:|---:|",
    ])
    for row in rows:
        err = row["prediction_errors"]
        lines.append(f"| {row['k']} | {err['complex_nmse']:.5f} | {err['gram_nmse']:.5f} | {err['cross_direction_loss']:.5f} |")
    lines.extend([
        "",
        "每帧分别计算预测中心相对同帧真值的复数平方误差能量比、空间矩阵 hᴴh 的 Frobenius 平方误差能量比，"
        "以及预测和真值均非零的干扰链路的平均 1−|ûᴴv̂|²。各指标按与 WSR 相同的路线和地图层级聚合。"
        "单条链路的公共相位会改变复数误差，空间矩阵与方向损失只反映可能改变接收功率的变化。",
        "",
        "## 预算演进与收敛",
        "",
        "首轮在每条开发路线固定 5 帧（共 80 帧）比较训练筛出的阶数、快照持有中心和四档方差倍率。"
        "采用 16 抽样、2 起点、48 步筛选，全部 624 帧以 32 抽样、4 起点、最多 160 步解算。"
        "随后固定 48 个开发机会，加倍抽样和迭代并增加起点复核。每个 K 的筛选候选、失败结果和完整波束保存在 `kK/screened/`。",
        "",
        "第二轮在每路线固定 6 帧（共 96 帧）比较 0、0.03125、0.09375、0.25 和 0.5 的方差倍率，并补充更高阶候选。"
        "筛选使用 32 抽样、3 起点、80 步，按真实开发 WSR 选定模型和方差。冻结后验、随机序列和求解器。"
        "最终每帧固定 320 步，含 MRT、正则化泄漏和 4 个复随机起点，以 64 个反向配对 Sobol 后验样本的平均 WSR 选束。"
        "每步在单位球上精确更新四端口方向，试探外推加速后保留较优目标值。后验均值、协方差和物理束保存在 `kK/dev-posterior.npz`、"
        "`kK/dev-beams.npz`。各文件的 SHA-256 登记于相应 `summary.json`。",
        "",
        "| K | 加倍预算验证帧 | 真实 WSR 变化 | 同一 256 样本上条件目标变化 | 640 步时仍触上限的帧占比 |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        check = row["convergence"]
        lines.append(f"| {row['k']} | {check['frames']} | {check['true_wsr_change']:+.4f} | "
                     f"{check['common_256_draw_conditional_objective_change']:+.4f} | {100*check['cap_fraction']:.1f}% |")
    lines.extend([
        "",
        "复核用 128 个抽样、最多 640 步和 9 个起点（含原束）。表中收敛判定要求同一帧所有起点连续三次目标变化均低于 10⁻⁷。"
        "两种预算的束放到同一套 256 样本上另算条件得分。有限预算、局部最优及后验模型失配均会影响结果。",
        "",
        "## Batch 1 CPU 交付",
        "",
        "| K | 实测帧 | P50 ms | P95 ms | P99 ms | 12 ms 按时率 | 实测束相对主表逐帧 WSR 最大绝对差 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        timing = row["latency"]
        if timing:
            lines.append(f"| {row['k']} | {timing['samples']} | {timing['p50']:.2f} | {timing['p95']:.2f} | "
                         f"{timing['p99']:.2f} | {timing['on_time_12ms']:.1%} | "
                         f"{timing['max_abs_true_wsr_error_vs_panel']:.5f} |")
    lines.extend([
        "",
        "先预热 3 次。从复制已经取得的 CSI 窗口开始计时，计入 AR 预测、协方差恢复、后验抽样、"
        "6 起点固定 320 步 CPU WMMSE，至物理波束就绪。48 次测量覆盖每条路线 f=25、41、57，"
        "624 次覆盖所有开发发送帧。原始时延、路线帧编号和实测输出见各 `kK/latency.npz`。"
        "共享工作站运行时的系统负载会影响尾部时延。",
        "",
        "## 复算",
        "",
        "在项目根目录执行。每个 K 的 refine 命令在缺少首轮记录时自动重做首轮。K24 按上述 K16 对 K8 的登记规则启动。",
        "",
        "```powershell",
        "$python = '.\\.research\\rt-env\\Scripts\\python.exe'",
        "& $python -B -m d2d_history.baseline_verify",
        "foreach ($k in 1,4,8,16) { & $python -B -m d2d_history.baseline_refine --k $k }",
        "& $python -B -m d2d_history.baseline_report",
    ])
    if 24 in [r["k"] for r in rows]:
        lines.extend(["& $python -B -m d2d_history.baseline_refine --k 24",
                      "& $python -B -m d2d_history.baseline_report --include-k24"])
    for row in rows:
        if row["latency"]:
            flag = "--full-latency" if row["latency"]["samples"]==624 else "--latency"
            lines.append(f"& $python -B -m d2d_history.baseline_refine --k {row['k']} {flag}")
    lines.extend(["& $python -B -m d2d_history.baseline_report"+(" --include-k24" if len(rows)==5 else ""),
                  "```",""])
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-k24",action="store_true")
    args = parser.parse_args()
    output = report([1,4,8,16,24] if args.include_k24 else [1,4,8,16])
    write_json(OUT/"summary.json",output)
    write_report(output)
    print(f"best K={output['best_k']} WSR={output['best_wsr']:.5f}, "
          f"K16-K8 95% CI={output['k16_minus_k8']['ci95']}, K24={output['k24_trigger_by_wmmse']}")
