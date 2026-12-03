"""Audit three fused-posterior WMMSE runs and pair the issued development beams by map."""
import hashlib
import json
from pathlib import Path

import numpy as np

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps
from .v3_doppler_control import OUT,V3


def run():
    dev=load_routes("dev")
    h=np.concatenate([r.h[r.frames] for r in dev])
    w=np.concatenate([np.tile(r.weights,(len(r.frames),1)) for r in dev])
    n=np.concatenate([np.full(len(r.frames),r.noise_w) for r in dev])
    ids=np.array([(r.map_id,r.route_id,f) for r in dev for f in r.frames])
    controls=["gaussian320","empirical0","empirical16","empirical64","empirical128","empirical256"]
    extra={"original196":"mixed-solver/seed-{}/mixed_rank.npz",
           "coordinate332":"coordinate-field/seed-{}/expanded-0.5.npz",
           "continuous":"continuous/seed-{}/mixed.npz",
           "scenarios":"scenarios/seed-{}/mixed.npz"}
    complete={k:v for k,v in extra.items() if all((V3/v.format(s)).exists() for s in range(3))}
    rows={}
    timings=[]
    sources={}
    artifacts={}
    def physical(key,beam):
        result=score_physical(h,beam,w,n)[1]
        rows.setdefault(key,[]).append(aggregate(ids[:,0],ids[:,1],result)["map_wsr"])
        return result
    for s in range(3):
        folder=OUT/f"seed-{s}"
        summary=json.loads((folder/"summary.json").read_bytes())
        receipt=json.loads((folder/"posterior.json").read_bytes())
        if file_digest(folder/"posterior.npz")!=receipt["sha256"]:raise ValueError("Changed development posterior")
        for path,sha in receipt["inputs_sha256"].items():
            if file_digest(ROOT/path)!=sha:raise ValueError(f"Changed scored source or fit: {path}")
            if path.endswith(".py"):sources[path]=sha
        candidates={k:folder/f"{k}.npz" for k in controls}
        candidates.update({k:V3/v.format(s) for k,v in complete.items()})
        for key,path in candidates.items():
            with np.load(path) as z:
                keys=np.column_stack([z[k] for k in ("map_id","route","frame")])
                np.testing.assert_array_equal(keys,ids)
                rate=physical(key,z["beam"])
                np.testing.assert_allclose(rate,z["wsr"],rtol=1e-8,atol=2e-6)
            artifacts[path.relative_to(ROOT).as_posix()]=file_digest(path)
        with np.load(V3/f"mixed-solver/seed-{s}/candidates.npz") as z,np.load(V3/f"doppler/seed-{s}/mixed196-decisions.npz") as q:
            np.testing.assert_array_equal(q["ids"],ids)
            np.testing.assert_array_equal(z["ids"],ids)
            chosen=q["doppler_mixed_local_rank"]
            physical("doppler196",z["beam"][np.arange(len(ids)),chosen])
        timings.append({k:summary[k] for k in ("workers","initialization_and_posterior_wall_seconds","solve_wall_seconds",
                                                "worker_seconds_sum","total_wall_seconds")})
    means={key:{m:float(np.mean([row[m] for row in runs])) for m in runs[0]} for key,runs in rows.items()}
    absolute={key:float(np.mean(list(scores.values()))) for key,scores in means.items()}
    primary_controls=("gaussian320","empirical64","empirical128","empirical256")
    strongest=max(primary_controls,key=absolute.get)
    by_control={key:{base:paired_maps(scr,means[base]) for base in primary_controls} for key,scr in rows.items()}
    ref={key:stats[strongest] for key,stats in by_control.items()}
    package=OUT/"sources"
    sources[Path(__file__).relative_to(ROOT).as_posix()]=file_digest(Path(__file__))
    for path,sha in sources.items():
        artifact=package/path
        artifact.parent.mkdir(parents=True,exist_ok=True)
        content=(ROOT/path).read_bytes()
        if hashlib.sha256(content).hexdigest()!=sha:raise ValueError(f"Source hash mismatch: {path}")
        if artifact.exists() and artifact.read_bytes()!=content:raise FileExistsError(artifact)
        if not artifact.exists():artifact.write_bytes(content)
    write_json(package/"sha256.json",sources)
    save=dict(protocol=PROTOCOL_ID,panel="development",frames=len(ids),seeds=[0,1,2],controls=primary_controls,
              strongest=strongest,absolute=absolute,three_percent_threshold=absolute[strongest]*1.03,
              scores_by_seed_map=rows,versus_strongest=ref,versus_each=by_control,
              pending_methods=sorted(set(extra)-set(complete)),timings=timings,artifacts_sha256=artifacts)
    write_json(OUT/"paired.json",save)
    labels={"gaussian320":"高斯 WMMSE 320","empirical0":"经验 WMMSE 0","empirical16":"经验 WMMSE 16",
            "empirical64":"经验 WMMSE 64","empirical128":"经验 WMMSE 128","empirical256":"经验 WMMSE 256",
            "original196":"196 束原混合排序","doppler196":"196 束多普勒与局部收缩排序","coordinate332":"332 束坐标扩展",
            "continuous":"连续优化","scenarios":"多场景混合排序"}
    text=["# 融合后验下的开发 WSR 与成本","",
          f"同一组 624 帧上，登记预算网格的最强同后验 WMMSE 为 **{labels[strongest]}**，三种子地图等权平均 **{absolute[strongest]:.5f} bit/s/Hz**。对应的 3% 目标为 **{absolute[strongest]*1.03:.5f}**。",
          "","## WMMSE 预算曲线","","| 预算 | 种子 0 | 种子 1 | 种子 2 | 地图与种子等权 |",
          "|---|---:|---:|---:|---:|"]
    for key in controls:
        vals=[float(np.mean(list(v.values()))) for v in rows[key]]
        text.append(f"| {labels[key]} | {vals[0]:.5f} | {vals[1]:.5f} | {vals[2]:.5f} | {absolute[key]:.5f} |")
    text+=["","## 与已发射波束直接配对","","| 方法 | 种子 0 | 种子 1 | 种子 2 | 均分 | 相对最强 WMMSE 的差 [95% 区间] | 相对增幅 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for key in ("original196","doppler196","coordinate332","continuous","scenarios"):
        if key not in ref:continue
        p=ref[key]
        v=p["seed_means"]
        lo,hi=p["ci95"]
        text.append(f"| {labels[key]} | {v[0]:.5f} | {v[1]:.5f} | {v[2]:.5f} | {p['model']:.5f} | {p['difference']:+.5f} [{lo:.5f}, {hi:.5f}] | {p['gain_pct']:+.3f}% |")
    text+=["","## 完整 624 帧的实际计算成本","",
           "| 种子 | 进程数 | 初始化和后验墙钟 s | 并行求解墙钟 s | 全程墙钟 s | 高斯 320 累计工作进程 s | 经验 64 累计工作进程 s | 经验 128 累计工作进程 s | 经验 256 累计工作进程 s |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,row in enumerate(timings):
        c=row["worker_seconds_sum"]
        vals=[row["initialization_and_posterior_wall_seconds"],row["solve_wall_seconds"],row["total_wall_seconds"],
              c["gaussian320"],c["empirical64"],c["empirical128"],c["empirical256"]]
        text.append(f"| {seed} | {row['workers']} | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
    text.extend(["","经验开销从经验分支开始计时，包含候选保护起点筛选。每次完整冷启动还要先计算相应的高斯热启动。每次运行的后验和求解墙钟、全部逐图差、条件目标收敛及源文件哈希见[配对归档](paired.json)。"])
    (OUT/"tables.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("strongest",strongest,absolute[strongest],{k:(v["model"],v["difference"],v["ci95"]) for k,v in ref.items()},flush=True)


if __name__=="__main__":run()
