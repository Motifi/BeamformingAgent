"""Validate and summarize the paired frozen-versus-LoRA training study."""
import argparse
from pathlib import Path
from statistics import fmean

from d2d_beamforming.simulation import ROOT, panel
from d2d_inkling.schema import SMALL_BACKBONES
from scripts.summarize_lfm_training_study import FIRST, WSR, check, read_json, table, validate_dev


STEPS = tuple(range(64, 513, 64))
LABEL = {"frozen": "全程冻结骨干", "lora": "第 193 步起使用 LoRA"}
FIRST_STAGE = "stage1-frozen-backbone"
SECOND_STAGE = {"frozen": "stage2-frozen-backbone", "lora": "stage2-lora"}
STAGE1_WSR_TOLERANCE = 0.002  # absolute tolerance in bit/s/Hz for each route


def read_run(directory, arm, seed):
    path = directory / arm / f"seed-{seed}" / "train-curve.json"
    curve = read_json(path)
    cfg, dev = curve["train_config"], panel("dev")
    train_maps = sorted({m for m, _, _ in panel("train").entries})
    check((curve["seed"], curve["backbone"], curve["base_revision"], curve["stage2_adapters"],
           curve["dev_scope"], curve["dev_panel"], curve["registered_dev_frames"]) ==
          (seed, "lfm2-230m", SMALL_BACKBONES["lfm2-230m"]["revision"], arm == "lora",
           "full", dev.id, dev.scored_frames), f"Incorrect study identity or development split in {path}")
    check((cfg["seed"], cfg["optimizer"], cfg["maps_train"], cfg["batch_frames"],
           cfg["grad_accum"], cfg["stage1_steps"], cfg["stage2_steps"], cfg["eval_steps"],
           cfg["first_decision"], cfg["last_decision"]) ==
          (seed, "adamw", 160, 4, 1, 192, 320, 64, 24, 62), f"Incorrect training budget in {path}")
    check(curve["training_maps"] == train_maps and
          curve["standardizer_frames"] == curve["available_train_frames"] == 12480,
          f"Training data differ from the registered 160 maps in {path}")
    check(curve["model_config"]["role_init_scale"] == 0.02 and
          curve["model_config"]["lora_rank"] == 8, f"Unexpected model configuration in {path}")
    rows = curve["evaluations"]
    check([row["total_steps"] for row in rows] == list(STEPS), f"Incomplete curve in {path}")
    previous = dict(unique_maps=0, unique_routes=0, unique_frames=0)
    limits = dict(unique_maps=160, unique_routes=320, unique_frames=12480)
    for row in rows:
        t = row["total_steps"]
        expected_stage, step = (FIRST_STAGE, t) if t <= 192 else (SECOND_STAGE[arm], t - 192)
        check((row["stage"], row["step"]) == (expected_stage, step), f"Incorrect stage in {path} at {t}")
        params = curve["optimizers"][expected_stage]
        group_names = {g["group"] for g in params["groups"]}
        check(params["name"] == "adamw" and
              all(g["optimizer"] == "AdamW" for g in params["groups"]) and
              group_names == ({"task", "lora"} if arm == "lora" and t > 192 else {"task"}),
              f"Optimizer groups do not match the stage in {path} at {t}")
        validate_dev(row["dev"], dev)
        ex = row["exposure"]
        check(ex["sampled_frames"] == 4 * t and
              all(previous[k] <= ex[k] <= limits[k] for k in limits) and
              0 < ex["unique_maps"] <= ex["unique_routes"] <= ex["unique_frames"] <= ex["sampled_frames"],
              f"Invalid or decreasing cumulative exposure in {path} at {t}")
        previous = ex
    return curve


def check_pair(frozen, lora):
    for key in ("training_maps", "model_config", "train_config"):
        check(frozen[key] == lora[key], f"Paired runs differ in {key}")
    check(frozen["optimizers"][FIRST_STAGE] == lora["optimizers"][FIRST_STAGE],
          "Paired runs differ in first-stage optimizer settings")
    for a, b in zip(frozen["evaluations"], lora["evaluations"], strict=True):
        step = a["total_steps"]
        check(a["exposure"] == b["exposure"], f"Paired exposures differ at step {step}")
        if step <= 192:
            for field in ("route_wsr", "route_first_beam_wsr"):
                left, right = a["dev"][field], b["dev"][field]
                check(all(abs(value - right[k]) <= STAGE1_WSR_TOLERANCE for k, value in left.items()),
                      f"First-stage route scores disagree at step {step} in {field}")


def summarize(directory):
    scores, individual = {}, []
    for seed in (0, 1):
        runs = {arm: read_run(directory, arm, seed) for arm in LABEL}
        check_pair(runs["frozen"], runs["lora"])
        for arm, run in runs.items():
            for row in run["evaluations"]:
                step, dev, exp = row["total_steps"], row["dev"], row["exposure"]
                wsr, first = dev[WSR], dev[FIRST]
                gap = wsr - first
                scores[arm, seed, step] = (wsr, gap)
                if step in (192, 256, 512):
                    individual.append([LABEL[arm], seed, step, f"{wsr:.3f}", f"{first:.3f}",
                                       f"{gap:+.3f}", exp["sampled_frames"],
                                       f"{exp['unique_maps']} / {exp['unique_routes']} / {exp['unique_frames']}"])
    lines = ["# 固定训练预算下的 LoRA 对照", "",
             "两个种子均用相同的 160 张训练地图，每步 4 帧。前 192 步仅训练任务模块。"
             "两组在第 193 步共同重置 AdamW，随后继续训练任务模块 320 步，"
             "其中一组同时更新最后四个注意力层的 rank-8 LoRA。", "",
             "每个检查点按理想交付评估 8 张开发地图、16 条路线、624 帧。"
             "逐帧策略用截至发送帧上一帧已送达的导频计算波束。首束复用策略将本模型在每条路线"
             "第 25 帧的波束用于该路线的全部评分帧。下表 WSR 均以 bit/s/Hz 计。", "",
             "## 训练覆盖与逐帧收益", ""]
    lines += table(["配置", "种子", "总步数", "逐帧 WSR", "首束复用 WSR", "逐帧减首束",
                    "累计抽取帧次", "不同图 / 路线 / 帧"], individual)
    lines += ["", "## 相同步数下的 LoRA 减全程冻结", "",
              "前一组差值比较逐帧 WSR，后一组比较各自的逐帧更新收益。均值对两个配对种子等权。", ""]
    paired = []
    for step in STEPS:
        if step < 192:
            continue
        numbers = []
        for index in (0, 1):
            diffs = [scores["lora", seed, step][index] - scores["frozen", seed, step][index]
                     for seed in (0, 1)]
            numbers.extend(f"{x:+.3f}" for x in (*diffs, fmean(diffs)))
        paired.append([step, *numbers])
    lines += table(["总步数", "WSR 差 · 种子 0", "WSR 差 · 种子 1", "WSR 差 · 均值",
                    "更新收益差 · 种子 0", "更新收益差 · 种子 1", "更新收益差 · 均值"], paired)
    lines += ["", "## 单帧交付", "", "本次对照未新增单帧时延测量。", ""]
    destination = directory / "report.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/lfm2-230m/studies/adapter-budget-v1")
    print(summarize(parser.parse_args().output))
