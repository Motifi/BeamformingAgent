"""Reconstruct each registered training draw and publish verified map/route coverage."""
import hashlib
import json

import numpy as np

from d2d_history.baseline import write_json
from d2d_history.data import load_routes
from .learned_report import OUT


def run():
    routes=load_routes("train")
    panel=np.array([(r,f) for r,route in enumerate(routes) for f in route.frames],dtype=np.int64)
    for path in OUT.glob("*/seed-*/metrics.json"):
        folder=path.parent
        cfg=json.loads((folder/"config.json").read_bytes())
        metric=json.loads(path.read_bytes())
        rng=np.random.default_rng(cfg["seed"])
        n=metric["train_draws"]
        draws=np.concatenate([rng.permutation(len(panel)) for _ in range(max(1,(n+len(panel)-1)//len(panel)))])[:n]
        selected=panel[draws]
        digest=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
        if digest!=cfg["draw_sha256"]:
            raise ValueError(f"Training draw identity changed for {folder}")
        maps=np.array([routes[r].map_id for r in selected[:,0]])
        map_counts={str(int(m)):int(np.count_nonzero(maps==m)) for m in np.unique(maps)}
        write_json(folder/"coverage.json",dict(draws=n,unique_frames=len(np.unique(draws)),
                   unique_routes=len(np.unique(selected[:,0])),unique_maps=len(map_counts),by_map=map_counts,
                   train_panel_frames=len(panel),sha256=digest))
        opts=cfg["arguments"]
        k=cfg["history"]
        if opts.get("enhanced") and k==8:
            predictor="K8 train-fitted 60-group transfer, FB4, AR6, FB5 and FB3 at 6 and 4 frames"
        elif opts.get("enhanced"):
            predictor=f"K{k} backtested local-horizon weighted mean with five suffix forecasts"
        else:
            predictor=cfg["forecast_dictionary"]
        samples=opts.get("samples",0)
        write_json(folder/"interface-metadata.json",dict(history=k,numeric_forecasts=predictor,
                   final_hidden_only=opts.get("context","lfm")!="identity",
                   backbone_adapter=opts.get("adapter","frozen"),context_layout=opts.get("context","lfm"),
                   solver_objective="mean conditional sampled WSR" if samples else "coherent signal with expected interference",
                   posterior_samples=samples,train_iterations=opts["train_refine"],eval_iterations=opts["eval_refine"],
                   row_channel="unconjugated H @ W",tx_power_watt=1e-4))


if __name__=="__main__":
    run()
