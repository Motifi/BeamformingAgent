"""Summarize the four-arm, two-seed LFM study from its completed development curves."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from d2d_beamforming.simulation import ROOT, panel
from d2d_inkling.schema import SMALL_BACKBONES
from d2d_inkling.train import nested_train_maps
from scripts.run_lfm_training_study import ARMS


STEPS = (64, 128, 192, 256)
FROZEN, LORA = "stage1-frozen-backbone", "stage2-lora"
WSR, FIRST = "mean_wsr_bit_s_hz", "first_beam_wsr_bit_s_hz"
LABELS = {
    "balanced-adamw-160": "角色 ×0.02 · AdamW · 160 图",
    "original-adamw-160": "原始角色 · AdamW · 160 图",
    "balanced-muon-160": "角色 ×0.02 · Muon + AdamW · 160 图",
    "balanced-adamw-40": "角色 ×0.02 · AdamW · 40 图",
}
COMPARISONS = (
    ("角色 ×0.02 减原始角色，AdamW、160 图", "balanced-adamw-160", "original-adamw-160"),
    ("Muon + AdamW 减 AdamW，角色 ×0.02、160 图", "balanced-muon-160", "balanced-adamw-160"),
    ("160 图减 40 图，角色 ×0.02、AdamW", "balanced-adamw-160", "balanced-adamw-40"),
)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def read_json(path):
    return json.loads(path.read_bytes())


def validate_dev(dev, cohort):
    routes = {f"{m}-{r}" for m, r, _ in cohort.entries}
    check((dev["delivery_assumption"], dev["maps"], dev["routes"], dev["frames"],
           dev["first_frame"], dev["last_frame"]) == ("ideal", 8, 16, 624, 25, 63),
          "Expected the complete 624-frame ideal-delivery development panel")
    for key, detail in ((WSR, "route_wsr"), (FIRST, "route_first_beam_wsr")):
        values = dev[detail]
        check(set(values) == routes, f"Route membership differs in {detail}")
        check(all(math.isfinite(v) and v >= 0 for v in values.values()), f"Invalid {detail}")
        # This registered panel contains exactly two routes in each of eight maps.
        check(math.isclose(dev[key], fmean(values.values()), abs_tol=1e-8),
              f"{key} differs from the equal-route, equal-map mean")


def expected_exposure(entries, seed):
    """Replay only the train sampler's indices. No channel archives are opened."""
    rng = np.random.default_rng(seed)
    seen = set()
    result = []
    for step in range(1, STEPS[-1] + 1):
        for _ in range(4):
            m, r, _ = entries[int(rng.integers(len(entries)))]
            seen.add((m, r, int(rng.integers(25, 64))))
        if step in STEPS:
            result.append(dict(sampled_frames=step * 4, unique_frames=len(seen),
                               unique_routes=len({(m, r) for m, r, _ in seen}),
                               unique_maps=len({m for m, _, _ in seen})))
    return result


def read_curve(directory, arm, seed):
    name, scale, optimizer, count = arm
    run = directory / name / f"seed-{seed}"
    c = read_json(run / "train-curve.json")
    cfg = c["train_config"]
    dev, train = panel("dev"), panel("train")
    check((c["seed"], c["backbone"], c["base_revision"], c["dev_scope"], c["dev_panel"],
           c["registered_dev_frames"], c["model_config"]["role_init_scale"]) ==
          (seed, "lfm2-230m", SMALL_BACKBONES["lfm2-230m"]["revision"], "full", dev.id, 624, scale),
          f"Unexpected identity, role scale, or panel in {run}")
    check((cfg["seed"], cfg["optimizer"], cfg["maps_train"], cfg["batch_frames"],
           cfg["grad_accum"], cfg["stage1_steps"], cfg["stage2_steps"], cfg["eval_steps"],
           cfg["first_decision"], cfg["last_decision"]) ==
          (seed, optimizer, count, 4, 1, 192, 64, 64, 24, 62), f"Training protocol differs in {run}")
    check(set(c["optimizers"]) == {FROZEN, LORA} and
          all(group["name"] == optimizer for group in c["optimizers"].values()), f"Optimizer in {run}")
    selected = nested_train_maps(train.entries, count)
    check(c["training_maps"] == sorted(selected), f"Incorrect registered training maps in {run}")
    entries = [e for e in train.entries if e[0] in selected]
    available = len(entries) * 39
    check(c["available_train_frames"] == c["standardizer_frames"] == available,
          f"Incorrect training pool or standardization coverage in {run}")
    evaluations = c["evaluations"]
    check([e["total_steps"] for e in evaluations] == list(STEPS), f"Incomplete curve in {run}")
    for row, exposure in zip(evaluations, expected_exposure(entries, seed), strict=True):
        t = row["total_steps"]
        stage, step = (FROZEN, t) if t <= 192 else (LORA, t - 192)
        suffix = f"-step{step}" if step < 192 and stage == FROZEN else ""
        filename = f"checkpoint-{stage}{suffix}.pt"
        check((row["stage"], row["step"], row["checkpoint"]) == (stage, step, filename)
              and (run / filename).is_file(), f"Missing or mislabeled checkpoint in {run} at step {t}")
        check(row["exposure"] == exposure, f"Training exposure differs in {run} at step {t}")
        validate_dev(row["dev"], dev)
    return c


def table(headers, rows):
    return ["| " + " | ".join(map(str, line)) + " |"
            for line in (headers, ["---"] * len(headers), *rows)]


def latency_section(directory, arm):
    path = directory / "latency-dev/score-dev.json"
    if not path.exists():
        return ["本次训练曲线的单帧计时样本数为 0。尚无独立的单帧时延记录。"]
    score = read_json(path)
    cohort = panel("dev")
    validate_dev(score, cohort)
    lat = score["latency_ms"]
    check((score["panel_id"], score["panel_scope"], lat["scope"], lat["measured_frames"],
           lat["measured_batch_size"], lat["frame_budget_ms"]) ==
          (cohort.id, "full", "all_scored_frames", 624, 1, 12.0), "Incomplete standalone latency run")
    check(all(math.isfinite(lat[k]) and lat[k] >= 0 for k in ("p50", "p95", "p99", "mean"))
          and lat["p50"] <= lat["p95"] <= lat["p99"] and 0 <= lat["on_time_rate"] <= 1,
          "Invalid measured latency")
    model = LABELS[arm] if arm else "单独计时的模型"
    return [f"{model}，种子 0。624 个开发发送帧逐帧计时，从导频打包到波束就绪。"
            f"平均 {lat['mean']:.2f} ms，P50 / P95 / P99 为 "
            f"{lat['p50']:.2f} / {lat['p95']:.2f} / {lat['p99']:.2f} ms。"
            f"12 ms 内完成的比例为 {lat['on_time_rate']:.1%}。"
            " [计时记录](latency-dev/score-dev.json)"]


def markdown(curves, latency, figure):
    lines = ["# LFM2.5-230M 开发集训练对照", "",
             "每次评估均覆盖 8 张地图、每图 2 条路线、每条 39 个发送帧（第 25 至 63 帧）。"
             "发送帧 f 的波束只使用截至 f−1 已送达的导频。每个发送端使用 0.1 mW，"
             "在理想交付下以真实信道计算 WSR（bit/s/Hz），先平均路线内各帧，再等权平均路线和地图。", "",
             "## 第 256 步的逐种子结果", "",
             "首束对照在每条路线保留该模型第 25 帧的波束，随后 38 帧原样复用。"
             "每组种子累计抽取 1,024 个训练帧次。末列依次为参与梯度更新的不同地图、路线、发送帧数量。", ""]
    final = []
    trajectory = []
    for arm, *_ in ARMS:
        for seed in (0, 1):
            rows = curves[arm, seed]["evaluations"]
            dev, exp = rows[-1]["dev"], rows[-1]["exposure"]
            coverage = f"{exp['unique_maps']} / {exp['unique_routes']} / {exp['unique_frames']}"
            final.append([LABELS[arm], seed, f"{dev[WSR]:.3f}", f"{dev[FIRST]:.3f}",
                          f"{dev[WSR] - dev[FIRST]:+.3f}", coverage])
            trajectory.append([LABELS[arm], seed, *(f"{row['dev'][WSR]:.3f}" for row in rows)])
    lines += table(["配置", "种子", "逐帧更新", "复用首束", "逐帧减首束", "图 / 路线 / 帧"], final)
    lines += ["", "## 等预算的配对差值", "",
              "每项按同一种子和同一开发集比较第 256 步 WSR。每个差值按下表配置的顺序相减。", ""]
    paired = []
    for label, left, right in COMPARISONS:
        diffs = [curves[left, seed]["evaluations"][-1]["dev"][WSR] -
                 curves[right, seed]["evaluations"][-1]["dev"][WSR] for seed in (0, 1)]
        paired.append([label, *(f"{v:+.3f}" for v in (*diffs, fmean(diffs)))])
    lines += table(["比较", "种子 0", "种子 1", "两种子均值"], paired)
    lines += ["", "## 各阶段的开发集 WSR", "",
              "第 1 至 192 步冻结骨干，只训练任务模块。第 193 至 256 步同时更新任务模块和 LoRA。"
              "每步使用 4 个训练帧，四次评估分别对应 256、512、768、1,024 个训练帧次。"
              "160 图和嵌套的 40 图分别提供 12,480 和 3,120 个训练帧，标准化使用各自的完整训练池。", ""]
    lines += table(["配置", "种子", "64 步 · 冻结", "128 步 · 冻结", "192 步 · 冻结", "256 步 · LoRA"],
                   trajectory)
    if figure:
        lines += ["", "![两种子下四组模型的开发集 WSR 曲线](study-curves.png)"]
    lines += ["", "## 单帧时延", "", *latency, ""]
    return "\n".join(lines)


def draw_plot(curves, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["AdamW, roles x0.02, 160 maps", "AdamW, original roles, 160 maps",
              "Muon + AdamW, roles x0.02, 160 maps", "AdamW, roles x0.02, 40 maps"]
    styles = [("#0072B2", "o", "-"), ("#D55E00", "s", "--"),
              ("#009E73", "^", "-."), ("#765398", "D", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True, sharey=True)
    for seed, ax in enumerate(axes):
        ax.axvspan(192, 256, color="#E7EDF4", zorder=0)
        for arm, style, label in zip(ARMS, styles, labels, strict=True):
            values = [e["dev"][WSR] for e in curves[arm[0], seed]["evaluations"]]
            color, marker, linestyle = style
            ax.plot(STEPS, values, color=color, marker=marker, linestyle=linestyle, label=label)
        ax.set(title=f"Seed {seed}", xlabel="Optimizer steps", xticks=STEPS, xlim=(57, 263))
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Development WSR (bit/s/Hz)")
    fig.suptitle("Development WSR over training", fontsize=14)
    fig.text(0.5, 0.24, "Frozen backbone through step 192. Shading marks the LoRA stage.",
             ha="center", fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.39, top=0.84)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize(directory, *, plot=True, latency_arm=None):
    curves = {(arm[0], seed): read_curve(directory, arm, seed) for arm in ARMS for seed in (0, 1)}
    common_model, common_train = None, None
    for c in curves.values():
        model = {k: v for k, v in c["model_config"].items() if k != "role_init_scale"}
        train = {k: v for k, v in c["train_config"].items() if k not in {"seed", "optimizer", "maps_train"}}
        if common_model is None:
            common_model, common_train = model, train
        check((model, train) == (common_model, common_train), "An uncontrolled hyperparameter differs")
    latency = latency_section(directory, latency_arm)
    if plot:
        draw_plot(curves, directory / "study-curves.png")
    out = directory / "study-report.md"
    out.write_text(markdown(curves, latency, plot), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/lfm2-230m/studies/architecture-optimizer-v1")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--latency-arm", choices=list(LABELS), help="Seed-0 configuration for latency-dev/score-dev.json")
    args = parser.parse_args()
    print(summarize(args.output, plot=not args.no_plot, latency_arm=args.latency_arm))
