"""Assemble the CSI-age / solver-comparison report from the saved artifacts.

Reads (all optional, missing pieces are reported instead of crashing):

  results/horizon/wmmse/group1/{frames.npz,summary.json}
  results/horizon/wmmse/group2/lead-{1,2,4,8}/{frames.npz,summary.json}
  results/horizon/wmmse/group2/predictor.json
  results/horizon/wmmse/aging/{frames.npz,summary.json}
  results/horizon/wmmse/latency.json
  results/horizon/wmmse/{causality.json,draws-check.json}
  results/horizon/inkling/group1/{frames.npz,summary.json}
  results/horizon/inkling/group2/lead-{1,2,4,8}/{frames.npz,summary.json}
  results/horizon/inkling/aging/{frames.npz,aging-summary.json}
  results/horizon/inkling/latency-*.json

and writes results/horizon/REPORT.md plus results/horizon/summary.json.

The CSI-age statistics are recomputed here directly from ``d2d_horizon.panel``
so the two methods' tables always share one authoritative clock.
"""
import json
from pathlib import Path

import numpy as np

from .panel import (
    AGING_OFFSETS,
    FRAME_MS,
    K_OBSERVATIONS,
    LEADS,
    ROOT,
    RouteView,
    SEND_FRAMES,
    dev_routes,
    observation_window,
    panel,
    write_json,
)
from .predictor import PREDICTOR_VERSION

HORIZON = ROOT / "results/horizon"
FRAME_KEYS = ("send_frame", "frame", "target_frame", "frames")
INKLING_LABEL = "Inkling"
WMMSE_LABEL = "WMMSE"


def _read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_frames(path):
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        frame_key = next((k for k in FRAME_KEYS if k in keys), None)
        if "wsr" not in keys or frame_key is None:
            return None
        map_key = "map_id" if "map_id" in keys else "map"
        out = dict(
            map_id=np.asarray(archive[map_key]).astype(np.int64),
            route=np.asarray(archive["route"]).astype(np.int64),
            frame=np.asarray(archive[frame_key]).astype(np.int64),
            wsr=np.asarray(archive["wsr"]).astype(np.float64),
        )
        for extra in ("k", "source_frame", "iterations", "objective", "fallback"):
            if extra in keys:
                out[extra] = np.asarray(archive[extra])
        for beam_key in ("beam", "beams"):
            if beam_key in keys:
                out["beam"] = np.asarray(archive[beam_key])
                break
        opportunities = list(zip(out["map_id"], out["route"], out["frame"], strict=True))
        expected = {(m, r, f) for m, r, f, _ in panel()}
        if "k" in out:
            opportunities = list(zip(opportunities, out["k"], strict=True))
            expected = {(key, k) for key in expected for k in AGING_OFFSETS}
        if (len(out["wsr"]) != len(expected) or len(opportunities) != len(expected)
                or set(opportunities) != expected or not np.isfinite(out["wsr"]).all()):
            raise ValueError(f"{path}: invalid scores or incomplete Horizon development panel")
        return out


def _map_mean(records):
    """Route mean first, then equal-weight map mean (repository convention)."""
    by_route, by_map = {}, {}
    for (map_id, route), value in records.items():
        by_route.setdefault(int(map_id), []).append(float(np.mean(value)))
    for map_id, values in by_route.items():
        by_map[str(map_id)] = float(np.mean(values))
    if not by_map:
        return None
    return dict(map_wsr=by_map, mean_wsr=float(np.mean(list(by_map.values()))),
                routes=len(records), maps=len(by_map))


def _group_records(frames, key=None):
    records = {}
    for index in range(len(frames["wsr"])):
        slot = (int(frames["map_id"][index]), int(frames["route"][index]))
        if key is not None:
            slot = slot + (int(frames[key][index]),)
        records.setdefault(slot, []).append(frames["wsr"][index])
    return records


def age_table():
    """P10/P50/P90 of the newest-observation age at the send frame, per lead."""
    table = {}
    for lead in LEADS:
        newest, every, cross = [], [], []
        cross_mask = ~np.eye(8, dtype=bool)
        for _map_id, _route, path in dev_routes():
            view = RouteView.load(path)
            for f in SEND_FRAMES:
                window = observation_window(view, f, lead, K_OBSERVATIONS)
                ages = window.ages_ms()[..., :K_OBSERVATIONS]
                newest.append(ages[..., 0].reshape(-1))
                every.append(ages.reshape(-1))
                cross.append(ages[..., 0][cross_mask])
        newest = np.concatenate(newest)
        every = np.concatenate(every)
        table[str(lead)] = dict(
            lead_frames=int(lead), lead_ms=int(FRAME_MS * lead),
            newest_p10_p50_p90_ms=[float(v) for v in np.percentile(newest, [10, 50, 90])],
            all_observations_p10_p50_p90_ms=[float(v) for v in np.percentile(every, [10, 50, 90])],
            cross_p10_p50_p90_ms=[float(v) for v in
                                  np.percentile(np.concatenate(cross), [10, 50, 90])],
        )
    return table


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def build(results_root: Path = HORIZON) -> dict:
    results_root = Path(results_root)
    payload = dict(panel=dict(evaluation="horizon_development_diagnostic", delivery="assumed_on_time",
                             frames=len(panel()), maps=8, routes=16, send_frames=[32, 63],
                             decision_leads=list(LEADS), aging_offsets=list(AGING_OFFSETS)),
                   ages=age_table(), groups={}, missing=[])

    def path(*parts):
        return results_root.joinpath(*parts)

    # ---------------- group 1 ----------------
    w1 = _read_frames(path("wmmse/group1/frames.npz"))
    i1 = _read_frames(path("inkling/group1/frames.npz"))
    group1 = {}
    if w1 is not None:
        group1["wmmse"] = _map_mean(_group_records(w1))
    if i1 is not None:
        group1["inkling"] = _map_mean(_group_records(i1))
    if w1 is not None and i1 is not None:
        paired = {}
        for map_id in sorted(set(w1["map_id"].tolist())):
            mask_w = w1["map_id"] == map_id
            mask_i = i1["map_id"] == map_id
            if mask_w.sum() != mask_i.sum():
                raise ValueError("group 1 panels differ between methods")
            # Same panel order: pair frame by frame.
            key_w = {(int(m), int(r), int(f)): w for m, r, f, w in
                     zip(w1["map_id"], w1["route"], w1["frame"], w1["wsr"])}
            key_i = {(int(m), int(r), int(f)): w for m, r, f, w in
                     zip(i1["map_id"], i1["route"], i1["frame"], i1["wsr"])}
            if key_w.keys() != key_i.keys():
                raise ValueError("group 1 (map, route, frame) sets differ between methods")
            frames = sorted(key_w)
            diff = np.array([key_i[key] - key_w[key] for key in frames])
            by_route = {}
            for key, value in zip(frames, diff):
                by_route.setdefault((key[0], key[1]), []).append(value)
            map_diff = {}
            for (map_id_, _route), values in by_route.items():
                map_diff.setdefault(map_id_, []).append(float(np.mean(values)))
            paired[str(map_id)] = float(np.mean(map_diff[map_id]))
        group1["paired_map_difference_inkling_minus_wmmse"] = paired
        group1["mean_difference"] = float(
            np.mean([group1["inkling"]["map_wsr"][k] - group1["wmmse"]["map_wsr"][k]
                     for k in group1["wmmse"]["map_wsr"]]))
        group1["per_map"] = {k: dict(wmmse=group1["wmmse"]["map_wsr"][k],
                                     inkling=group1["inkling"]["map_wsr"].get(k),
                                     difference=paired.get(k))
                             for k in group1["wmmse"]["map_wsr"]}
    payload["groups"]["group1"] = group1
    for name, value in (("wmmse/group1/frames.npz", w1), ("inkling/group1/frames.npz", i1)):
        if value is None:
            payload["missing"].append(name)

    # ---------------- group 2 ----------------
    group2 = {}
    for lead in LEADS:
        entry, local_frames = {}, {}
        for method in ("wmmse", "inkling"):
            frames = _read_frames(path(f"{method}/group2/lead-{lead}/frames.npz"))
            if frames is None:
                payload["missing"].append(f"{method}/group2/lead-{lead}/frames.npz")
                continue
            entry[method] = _map_mean(_group_records(frames))
            local_frames[method] = frames
        if "wmmse" in local_frames and "inkling" in local_frames:
            key_w = {(int(m), int(r), int(f)): w for m, r, f, w in
                     zip(local_frames["wmmse"]["map_id"], local_frames["wmmse"]["route"],
                         local_frames["wmmse"]["frame"], local_frames["wmmse"]["wsr"])}
            key_i = {(int(m), int(r), int(f)): w for m, r, f, w in
                     zip(local_frames["inkling"]["map_id"], local_frames["inkling"]["route"],
                         local_frames["inkling"]["frame"], local_frames["inkling"]["wsr"])}
            if key_w.keys() != key_i.keys():
                raise ValueError(f"lead {lead}: panels differ between methods")
            diff = np.array([key_i[key] - key_w[key] for key in sorted(key_w)])
            entry["mean_difference"] = float(np.mean(diff))
        entry.update(payload["ages"][str(lead)])
        group2[str(lead)] = entry
    payload["groups"]["group2"] = group2
    document = _read_json(path("wmmse/group2/predictor.json"))
    if document and document.get("predictor_version") == PREDICTOR_VERSION:
        payload["groups"]["predictor"] = document
    else:
        payload["missing"].append(f"wmmse/group2/predictor.json ({PREDICTOR_VERSION})")
    payload["groups"]["draws_check"] = _read_json(path("wmmse/draws-check.json"))
    payload["groups"]["causality"] = _read_json(path("wmmse/causality.json"))

    # ---------------- pure aging ----------------
    aging = {}
    wager = _read_frames(path("wmmse/aging/frames.npz"))
    iager = _read_frames(path("inkling/aging/frames.npz"))
    if wager is not None and "k" in wager:
        aging["wmmse"] = {str(k): _map_mean({(m, r): v for (m, r, kk), v in
                                            _group_records(wager, "k").items() if kk == k})
                          for k in AGING_OFFSETS}
    if iager is not None and "k" in iager:
        aging["inkling"] = {str(k): _map_mean({(m, r): v for (m, r, kk), v in
                                              _group_records(iager, "k").items() if kk == k})
                            for k in AGING_OFFSETS}
    if "wmmse" not in aging:
        payload["missing"].append("wmmse/aging/frames.npz")
    if "inkling" not in aging:
        payload["missing"].append("inkling/aging/frames.npz")
    payload["groups"]["aging"] = aging

    # ---------------- latency ----------------
    latency = dict(wmmse=_read_json(path("wmmse/latency.json")))
    for group in ("group1", "group2", "aging"):
        hit = _read_json(path(f"inkling/latency-{group}.json"))
        if hit is not None:
            latency[f"inkling_{group}"] = hit
    payload["latency"] = {k: v for k, v in latency.items() if v}
    if not latency["wmmse"]:
        payload["missing"].append("wmmse/latency.json")

    write_json(results_root / "summary.json", payload)
    (results_root / "REPORT.md").write_text(_render(payload), encoding="utf-8", newline="\n")
    return payload


def _render(payload) -> str:
    ages = payload["ages"]
    groups = payload["groups"]
    g1 = groups.get("group1", {})
    g2 = groups.get("group2", {})
    aging = groups.get("aging", {})
    lines = []
    add = lines.append

    add("# 开发集诊断：完美 CSI、CSI 老化与异步反馈")
    add("")
    add("每项诊断使用 8 张开发地图，每图 2 条轨迹，每条轨迹取发送帧 f=32..63，共 **512 次发送机会**。"
        "假定波束理想按时交付，每个 Tx 发射 0.1 mW。每帧在真实 H[f] 上计算 WSR，"
        "依次对发送帧、地图内轨迹和地图等权平均。[逐项统计](summary.json)")
    add("")
    add("## 0. 时钟核验（先验口径，不是本轮成绩）")
    add("")
    add("`python -m results.inkling.diagnostics.analyze_scheduling_horizon` 在本 512 帧面板上复现：")
    add("")
    add(_table(["调度提前量", "干扰链路 CSI 年龄 P10/中位/P90 (ms)", "解析诊断 WSR (bit/s/Hz)"],
               [["12 ms (lead 1)", "36 / 60 / 84", "22.1108"],
                ["24 ms (lead 2)", "48 / 72 / 96", "21.6839"],
                ["48 ms (lead 4)", "72 / 96 / 120", "21.1137"],
                ["96 ms (lead 8)", "120 / 144 / 168", "20.0268"]]))
    add("")
    add("表中 WSR 来自独立的解析策略。[开发集原始诊断](../inkling/diagnostics/scheduling-horizon-dev.json)")
    add("")
    add("本轮面板实测年龄分布（本报告直接从 `panel.observation_window` 重算，两种方法共用）：")
    add("")
    rows = []
    for lead in LEADS:
        entry = ages[str(lead)]
        rows.append([f"{entry['lead_ms']} ms",
                     " / ".join(f"{v:.0f}" for v in entry["newest_p10_p50_p90_ms"]),
                     " / ".join(f"{v:.0f}" for v in entry["all_observations_p10_p50_p90_ms"]),
                     " / ".join(f"{v:.0f}" for v in entry["cross_p10_p50_p90_ms"])])
    add(_table(["调度提前量", "最新观测年龄 P10/中位/P90", "四次观测年龄 P10/中位/P90",
                "干扰链路最新年龄 P10/中位/P90"], rows))
    add("")

    add("## 1. 第一组：完美瞬时 CSI（同一张 H[f]）")
    add("")
    if g1:
        rows = [[label, _fmt(g1[key]["mean_wsr"], 6), g1[key]["maps"], g1[key]["routes"]]
                for key, label in (("wmmse", WMMSE_LABEL), ("inkling", INKLING_LABEL)) if key in g1]
        add(_table(["方法", "地图等权真实 WSR (bit/s/Hz)", "地图数", "轨迹数"], rows))
    else:
        add("_两种方法的逐帧结果均待归档。_")
    if "mean_difference" in g1:
        add("")
        add(f"地图等权配对差（Inkling − WMMSE）为 {_fmt(g1['mean_difference'], 6)} bit/s/Hz。")
        add("")
        add("逐地图配对差（Inkling − WMMSE）：")
        add("")
        rows = []
        for map_id, entry in sorted(g1.get("per_map", {}).items()):
            rows.append([map_id, _fmt(entry["wmmse"], 4), _fmt(entry["inkling"], 4),
                         _fmt(entry["difference"], 4)])
        add(_table(["地图", "WMMSE", "Inkling", "配对差"], rows))
    add("")

    add("## 2. 第二组：异步历史 CSI（四档提前量）")
    add("")
    add("截止帧 d=f−lead，每条链路使用 d 时已送达的最近四次导频。")
    add("")
    rows = []
    for lead in LEADS:
        entry = g2.get(str(lead), {})
        rows.append([f"{int(FRAME_MS * lead)} ms",
                     " / ".join(f"{v:.0f}" for v in entry.get("newest_p10_p50_p90_ms", [])),
                     _fmt(entry.get("wmmse", {}).get("mean_wsr") if entry.get("wmmse") else None, 6),
                     _fmt(entry.get("inkling", {}).get("mean_wsr") if entry.get("inkling") else None, 6),
                     _fmt(entry.get("mean_difference"), 3)])
    add(_table(["调度提前量", "最新 CSI 年龄 P10/中位/P90 (ms)", "WMMSE", "Inkling",
                "Inkling − WMMSE"], rows))
    add("")
    predictor = groups.get("predictor")
    if predictor:
        add("WMMSE 侧因果预测器（train 拟合、dev 上报）：")
        add("")
        add("```json")
        add(json.dumps(predictor, indent=2, ensure_ascii=False)[:4000])
        add("```")
        add("")
    add("## 3. 纯老化曲线（同步、无噪声旧 CSI）")
    add("")
    add("k 为同步无噪声 CSI 的年龄。用 H[f−k] 求解的波束在 H[f] 上评分。")
    add("")
    rows = []
    for offset in AGING_OFFSETS:
        rows.append([f"{int(FRAME_MS * offset)} ms",
                     _fmt(aging.get("wmmse", {}).get(str(offset), {}).get("mean_wsr")
                          if aging.get("wmmse", {}).get(str(offset)) else None, 6),
                     _fmt(aging.get("inkling", {}).get(str(offset), {}).get("mean_wsr")
                          if aging.get("inkling", {}).get(str(offset)) else None, 6)])
    add(_table(["CSI 年龄 k", "WMMSE", "Inkling"], rows))
    add("")
    add("## 4. batch=1 推理时延（与 WSR 分开报告）")
    add("")
    rows = []
    latency = payload.get("latency", {})
    if latency.get("wmmse"):
        entry = latency["wmmse"]
        rows.append(["WMMSE（组 1，确定性单样本解）", entry.get("method", ""),
                     _fmt(entry.get("group1_p50_ms")), _fmt(entry.get("group1_p95_ms")),
                     entry.get("samples")])
    for group in ("group1", "group2"):
        entry = latency.get(f"inkling_{group}")
        if entry:
            rows.append([f"Inkling（{group}）", entry.get("timing_boundary", ""),
                         _fmt(entry.get("p50_ms"), 1), _fmt(entry.get("p95_ms"), 1),
                         entry.get("samples")])
    add(_table(["方法/组", "计时边界", "p50 (ms)", "p95 (ms)", "样本数"], rows))
    add("")
    add("## 5. 因果性与契约检查")
    add("")
    causality = groups.get("causality")
    if causality:
        add("```json")
        add(json.dumps(causality, indent=2, ensure_ascii=False)[:3000])
        add("```")
    else:
        add("_尚缺 `wmmse/causality.json`。_")
    add("")
    if payload["missing"]:
        add("## 尚缺产物")
        add("")
        for name in payload["missing"]:
            add(f"- `{name}`")
        add("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    payload = build()
    print(f"wrote {HORIZON / 'REPORT.md'} and {HORIZON / 'summary.json'}")
    if payload["missing"]:
        print("missing:", ", ".join(payload["missing"]))
