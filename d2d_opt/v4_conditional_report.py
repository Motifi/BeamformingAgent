"""Pool three seeds per development map and audit when conditional re-ranking changes decisions."""
import argparse
import json
import numpy as np
from .v4_conditional import OUT
from d2d_history.baseline import write_json
from d2d_history.statistics import paired_maps


def avg_map(rows):
    return {k:float(np.mean([s[k] for s in rows])) for k in rows[0]}


def summarize(with_solve):
    raw=[json.loads((OUT/f"seed-{s}/result.json").read_bytes()) for s in range(3)]
    results=[j["results"] for j in raw]
    base=avg_map([j["empirical"]["map_wsr"] for j in results])
    best=avg_map([j["v3-learned"]["map_wsr"] for j in results])
    report={}
    for k in results[0]:
        rows=[j[k] for j in results]
        maps=[r["map_wsr"] for r in rows]
        entry=dict(vs_empirical=paired_maps(maps,base),vs_v3_learned=paired_maps(maps,best))
        if "pair_accuracy" in rows[0]:
            w=np.array([r["informative_pairs"] for r in rows])
            null=np.array([r["deep_nulls"] for r in rows])
            entry.update(pair_accuracy=float(np.average([r["pair_accuracy"] for r in rows],weights=w)),
                         deep_null_link_count=int(null.sum()), informative_pairs=int(w.sum()),
                         deep_null_log_leakage_mae=float(np.average([r["log_leakage_mae"] for r in rows],weights=null)),
                         deep_null_complex_mae=float(np.average([r["normalized_absolute_complex_error"] for r in rows],weights=null)))
            changes=[];numerical=[];mean_gains=[];winners=[]
            for s in range(3):
                with np.load(OUT/f"seed-{s}/fixed-candidates.npz") as z:
                    actual=z["true_wsr"]
                    scores=z[f"{k}_scores"];sel=z[f"{k}_choice"]
                    previous=z["empirical_choice"]
                    delta=actual[np.arange(len(sel)),sel]-actual[np.arange(len(sel)),previous]
                    changes.extend(sel!=previous)
                    numerical.extend(abs(delta)>1e-6)
                    mean_gains.extend(delta[abs(delta)>1e-6])
                    winners.extend(sel)
            entry.update(choice_changed=int(np.sum(changes)),material_wsr_changed_at_1e_6=int(np.sum(numerical)),
                         mean_gain_on_changed=float(np.mean(mean_gains)) if len(mean_gains) else 0.,
                         improved_frames=int(np.count_nonzero(np.array(mean_gains)>0)),
                         selected_counts=np.bincount(winners,minlength=10).tolist())
        report[k]=entry
    solve=None
    if with_solve:
        files=[json.loads((OUT/f"seed-{s}/wmmse.json").read_bytes()) for s in range(3)]
        entries=[j["scores"] for j in files]
        equal=avg_map([r["empirical"]["map_wsr"] for r in entries])
        solve={}
        for k in entries[0]:
            maps=[j[k]["map_wsr"] for j in entries]
            solve[k]=dict(vs_same_budget_empirical=paired_maps(maps,equal),vs_v3_learned=paired_maps(maps,best),
                          vs_original=paired_maps(maps,base),conditional_gain_64_to_128=float(np.mean(
                          [r[k]["conditional_64_to_128_gain"] for r in entries])))
    data=dict(paired_scope="Same eight development maps. Average seeds within map; 50000 registered whole-map draws. Exploratory.",
              frames=624,train_frames=960,training_link_examples=131910,steps={
                 "training_s":json.loads((OUT/"fit.json").read_bytes())["seconds"],
                 "ranking_s":[r["seconds"] for r in raw],
                 "refinement_s":[r["seconds"] for r in files] if with_solve else []},
              ranking=report,wmmse=solve)
    write_json(OUT/("comparison.json" if with_solve else "ranking.json"),data)
    for k,v in report.items():print(k,v["vs_empirical"]["model"],v["vs_empirical"]["difference"],v["vs_empirical"]["ci95"])
    if solve:print("matched fresh WMMSE",solve["conditional-half"]["vs_same_budget_empirical"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--with-solve",action="store_true")
    summarize(cli.parse_args().with_solve)
