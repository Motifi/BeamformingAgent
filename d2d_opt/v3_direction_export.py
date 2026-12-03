"""Recreate and archive every physical candidate with a per-frame score identity check."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import TX_POWER
from d2d_beamforming.simulation import file_digest
from d2d_history.baseline import save_npz,write_json
from d2d_history.data import load_routes
from .rate_rank import projections,rate
from .v3_direction import DirectionNet,OUT
from .v3_direction_eval import CONTROL,RANKED,archived,candidate_sets,joint_library


def export(seed):
    t=perf_counter()
    folder=OUT/f"seed-{seed}"
    cfg=json.loads((folder/"fit.json").read_bytes())
    torch.set_num_threads(2)
    net=DirectionNet(cfg["features"])
    net.load_state_dict(torch.load(folder/"net.pt",map_location="cpu",weights_only=True))
    net.eval()
    with np.load(OUT/"dev.npz") as a:
        dev={k:a[k] for k in ("f","d","meta","ids","mu","frame","scale","rho")}
    ids=dev["ids"]
    with np.load(folder/"dev-candidates.npz") as a:
        np.testing.assert_array_equal(ids,a["ids"])
        expected=a["true_wsr"]
    mean,err,_=joint_library(net,dev)
    anchors=np.stack([archived(CONTROL,ids),archived(RANKED/f"seed-{seed}/n32-s8-multiple-matched/ranked.npz",ids)],axis=1)
    offset=0
    rows=[]
    for r in load_routes("dev"):
        gain=np.sqrt(TX_POWER/r.noise_w)
        for fs in np.array_split(r.frames,6):
            sl=slice(offset,offset+len(fs))
            offset=sl.stop
            np.testing.assert_array_equal(ids[sl],[(r.map_id,r.route_id,f) for f in fs])
            wt=np.tile(r.weights,(len(fs),1))
            pool,n=candidate_sets(mean[sl]*gain,err[sl]*gain,wt,anchors[sl])
            scores=(rate(projections(r.h[fs].astype(np.complex128)/np.sqrt(r.noise_w),pool))*wt[:,None]).sum(-1)
            np.testing.assert_array_equal(scores.astype(np.float32),expected[sl])
            rows.append(pool)
    out=folder/"candidate-beams.npz"
    beams=np.concatenate(rows)
    save_npz(out,ids=ids,map_id=ids[:,0],route=ids[:,1],frame=ids[:,2],beam=beams)
    write_json(folder/"candidate-beams.json",dict(seed=seed,shape=list(beams.shape),dtype=str(beams.dtype),
        physical="sqrt(watt), axes [frame,candidate,Tx,port]",standalone_count=n,
        ids="map_id, route_id, send_frame",verification="Every candidate WSR cast to archived float32 matched exactly.",
        sha256=file_digest(out),seconds=perf_counter()-t))
    print(seed,out,beams.shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    export(p.parse_args().seed)
