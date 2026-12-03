"""Score the locked K24 ranker with matched full and identity backbone development runs."""
import json

import numpy as np

from d2d_beamforming.metrics import TX_POWER,score_physical
from d2d_beamforming.simulation import ROOT,file_digest
from d2d_history.baseline import aggregate,write_json
from d2d_history.data import PROTOCOL_ID,load_routes
from d2d_history.statistics import paired_maps

OUT=ROOT/"results/optimization-v2"
ARMS={"lfm":"hidden-multiscale-implicit-t1024-k24",
      "identity":"hidden-multiscale-implicit-identity-t1024-k24"}


def run():
    dev=load_routes("dev")
    keys=[(r.map_id,r.route_id,f) for r in dev for f in r.frames]
    score={}
    pair_rng={}
    for context,arm in ARMS.items():
        entries=[]
        for sid in (0,1,2):
            source=OUT/"learned"/arm/f"seed-{sid}"
            cfg=json.loads((source/"config.json").read_bytes())
            assert cfg["arguments"]["context"]==context
            path=OUT/f"rank-transfer-{arm}"/f"seed-{sid}"/"n32-s8-multiple-matched"
            meta=json.loads((path/"summary.json").read_bytes())
            assert meta["draws"]==32 and meta["steps"]==8 and meta["multiple"] and meta["k"]==24
            rng=(meta["ranker_sha256"],meta["rank_folder"],cfg["draw_sha256"])
            assert pair_rng.setdefault(sid,rng)==rng
            with np.load(path/"ranked.npz") as a:
                ids=list(zip(a["map_id"],a["route"],a["frame"]))
                assert ids==keys
                beam=a["beam"]
                archived=a["wsr"]
            values=[]
            first=[]
            j=0
            for route in dev:
                n=len(route.frames)
                w=beam[j:j+n]
                g=route.h[route.frames]
                _,v,power=score_physical(g,w,route.weights,route.noise_w)
                np.testing.assert_allclose(power,TX_POWER,rtol=1e-6)
                np.testing.assert_allclose(v,archived[j:j+n],rtol=2e-7,atol=1e-6)
                values.extend(v)
                first.extend(score_physical(g,np.broadcast_to(w[:1],w.shape),route.weights,route.noise_w)[1])
                j+=n
            maps,routes,_=np.asarray(ids).T
            stats=aggregate(maps,routes,np.array(values))
            reused=aggregate(maps,routes,np.array(first))
            entries.append(dict(seed=sid,wsr=stats["mean_wsr_bit_s_hz"],map_wsr=stats["map_wsr"],
                                first_wsr=reused["mean_wsr_bit_s_hz"],weights_sha256=file_digest(source/"checkpoint.pt"),
                                beams_sha256=file_digest(path/"ranked.npz"),ranker_sha256=meta["ranker_sha256"]))
        score[context]=entries
    control={key:float(np.mean([e["map_wsr"][key] for e in score["identity"]])) for key in score["identity"][0]["map_wsr"]}
    paired=paired_maps([e["map_wsr"] for e in score["lfm"]],control)
    delta=[l["wsr"]-i["wsr"] for l,i in zip(score["lfm"],score["identity"])]
    summary=dict(protocol=PROTOCOL_ID,frames=624,maps=8,development_only=True,
                 selection="After configuration lock. Same seed-specific ranker weights, history, draw count, 8 updates and candidate generation. Candidate beams can differ with the fitted posterior.",
                 encoding={"lfm":"Final hidden state of the complete pretrained decoder",
                           "identity":"Identical numeric and context tokens, normalized directly before the trained head. The frozen export function calls the archived model.encode for both arms."},
                 arms=score,paired_full_minus_identity=paired,per_seed_difference=delta)
    write_json(OUT/"learned"/"final-ranker-backbone-ablation.json",summary)
    print(paired,delta,flush=True)


if __name__=="__main__":
    run()
