"""Build the development-only paired tables for the new complex beam heads."""
import json
from pathlib import Path
import numpy as np
from d2d_history.baseline import write_json
from d2d_history.statistics import paired_maps
from .v3_beam_cache import OUT


def read(p):return json.loads(p.read_bytes())


def compare(rows,base):
    center={m:float(np.mean([v[m] for v in base])) for m in base[0]}
    return paired_maps(rows,center)


def report():
    configs=("t1024-h5","field-t1536-h9","teacher-wsr-t1536","teacher-teacher-t1536")
    result={}
    for c in configs:
        files=sorted((OUT/c).glob("seed-*/summary.json"))
        if not files:continue
        rows=[read(f) for f in files]
        seednames=[f.parent.name for f in files]
        maps=lambda name,metric:[r[name][metric]["map_wsr"] for r in rows]
        data=dict(seeds=seednames,causal_vs_control=compare(maps("ranked","selected"),[r["control"]["map_wsr"] for r in rows]),
                  causal_vs_frozen_rank=compare(maps("ranked","selected"),[r["old_ranked"]["map_wsr"] for r in rows]),
                  native_causal_vs_anchor=compare(maps("native","selected"),maps("native","anchor")),
                  primary_vs_frozen_rank=compare(maps("ranked","primary"),maps("ranked","anchor")),
                  upper_vs_frozen_rank=compare(maps("ranked","upper"),maps("ranked","anchor")),
                  training_sec=[r["train_seconds"] for r in rows],coverage=[r["unique_training_frames"] for r in rows])
        if all((f.parent/"untrained.json").exists() for f in files):
            fresh=[read(f.parent/"untrained.json") for f in files]
            data["causal_vs_untrained_same_head"]=compare(maps("ranked","selected"),[v["ranked"]["selected"]["map_wsr"] for v in fresh])
        if all((f.parent/"expansion/summary.json").exists() for f in files):
            extended=[read(f.parent/"expansion/summary.json") for f in files]
            data["expansions"]={}
            for k in ("1","4","12","84"):
                d=[x["expansions"][k] for x in extended]
                data["expansions"][k]=dict(upper_vs_old84=compare([v["upper"]["map_wsr"] for v in d],
                    [v["old_upper"]["map_wsr"] for v in extended]),causal_vs_control=compare([v["causal"]["map_wsr"] for v in d],
                    [v["control"]["map_wsr"] for v in extended]))
        if all((f.parent/"absolute/summary.json").exists() for f in files):
            abs_rows=[read(f.parent/"absolute/summary.json")["methods"] for f in files]
            data["absolute"]={mode:{k:compare([r[mode][k]["wsr"]["map_wsr"] for r in abs_rows],[r["control"]["map_wsr"] for r in rows])
                    for k in ("1","4","12","84")} for mode in ("original","corrected","blend")}
        if "direction_audit" in rows[0]:
            data["directions"]=[r["direction_audit"] for r in rows]
        result[c]=data
    controls=sorted((OUT.parent/"directions").glob("seed-*/strong-control.json"))
    if controls:
        records=[read(p)["scores"]["empirical128"]["score"] for p in controls]
        strongest=max(records,key=lambda r:r["mean_wsr_bit_s_hz"])
        for key in result:
            results=[read(f)["ranked"]["selected"]["map_wsr"] for f in sorted((OUT/key).glob("seed-*/summary.json"))]
            result[key]["causal_vs_strongest_new_empirical128"]=paired_maps(results,strongest["map_wsr"])
            if "expansions" in result[key]:
                cap=result[key]["expansions"]["84"]["upper_vs_old84"]["model"]
                result[key]["upper_margin_relative_new_3pct_line"]=cap-1.03*strongest["mean_wsr_bit_s_hz"]
    paired={}
    for lhs,rhs in (("teacher-teacher-t1536","field-t1536-h9"),("teacher-teacher-t1536","teacher-wsr-t1536"),
                    ("field-t1536-h9","teacher-wsr-t1536")):
        left=sorted((OUT/lhs).glob("seed-*/summary.json"));right=sorted((OUT/rhs).glob("seed-*/summary.json"))
        if len(left)!=3 or len(right)!=3:continue
        for role in ("selected","primary","upper"):
            paired[f"{lhs}_minus_{rhs}_{role}"]=compare([read(p)["ranked"][role]["map_wsr"] for p in left],
                                                      [read(p)["ranked"][role]["map_wsr"] for p in right])
    files=sorted((OUT/"teacher-teacher-t1536").glob("seed-*/step-diagnostic.json"))
    interventions={}
    if len(files)==3:
        values=[read(p)["metrics"] for p in files]
        for name in values[0]:
            interventions[name]=compare([v[name]["map_wsr"] for v in values],[v["anchor"]["map_wsr"] for v in values])
    write_json(OUT/"teacher-paired.json",dict(paired=paired,post_decision=interventions))
    p=OUT/"development-comparison.json"
    write_json(p,result)
    for name,row in result.items():
        a=row["causal_vs_control"];b=row["causal_vs_frozen_rank"]
        print(name,len(row["seeds"]),a["model"],a["difference"],b["difference"],b["ci95"])
        if "expansions" in row:
            print("Expanded all",row["expansions"]["84"]["upper_vs_old84"])


if __name__=="__main__":report()
