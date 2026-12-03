"""Fixed candidate selection and new WMMSE beams with the same causal local-risk posterior."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_beamforming.simulation import ROOT, TX_POWER, file_digest
from d2d_history.baseline import aggregate, batch, save_npz, write_json
from d2d_history.data import load_routes
from d2d_history.statistics import paired_maps
from .rate_rank import Ranker, projections, rate
from .v3_direction import OUT as DIRECTIONS
from .v3_direction_api import JointDirections
from .v3_direction_eval import POST, OLD, candidate_sets, conditional_and_rank, objective
from .v3_local_risk import METHODS, calibrated, historical_errors


OUT = ROOT/"results/optimization-v3/local-risk"
SQRT_POWER = np.sqrt(TX_POWER)


def run(seed):
    start = perf_counter()
    frozen = DIRECTIONS/f"seed-{seed}"
    out = OUT/f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    registered = json.loads((frozen/"candidate-beams.json").read_bytes())
    bank_file = frozen/"candidate-beams.npz"
    if file_digest(bank_file) != registered["sha256"]:
        raise ValueError("Fixed candidate bank changed")
    with np.load(bank_file, allow_pickle=False) as data:
        ids, old_bank = data["ids"], data["beam"]
    with np.load(frozen/"dev-candidates.npz", allow_pickle=False) as score:
        np.testing.assert_array_equal(ids, score["ids"])
        labels = score["score_order"].tolist()
        old_joint = score["causal_scores"][..., labels.index("joint")]
        old_rank = score["causal_scores"][..., labels.index("ranked")]
        old_combo = score["causal_scores"][..., labels.index("combined")]
    with np.load(POST, allow_pickle=False) as record:
        np.testing.assert_array_equal(ids, np.column_stack([record[k] for k in ("map_id","route","frame")]))
        covariance = record["covariance"]
    netfile = OLD/f"rate-rank-latest24/s512-stride4/seed-{seed}/ranker.pt"
    ranker = Ranker(58).eval()
    ranker.load_state_dict(torch.load(netfile, weights_only=True, map_location="cpu"))
    prior = JointDirections(seed)
    torch.set_num_threads(1)
    directions = json.loads((frozen/"development.json").read_bytes())
    n = directions["standalone_count"]
    assert (len(ids), n, old_bank.shape[1]) == (624, 40, 76)
    beams_out, scores_out, indices_out, ratios = {}, {}, {}, []
    offset = 0
    old_score_error = 0.
    for route in load_routes("dev"):
        gain = np.sqrt(TX_POWER/route.noise_w)
        for fs in np.array_split(route.frames, 6):
            ix = slice(offset, offset+len(fs))
            offset = ix.stop
            np.testing.assert_array_equal(ids[ix], [(route.map_id,route.route_id,f) for f in fs])
            history = batch(route,24,fs)
            point, innovations = prior.posterior(history)
            point, innovations = point*gain, innovations*gain
            x = history.astype(complex)*gain
            local = historical_errors(x, point)
            alternatives, ratio = calibrated(innovations, local)
            ratios.append(ratio)
            weights = np.tile(route.weights,(len(fs),1))
            fixed = old_bank[ix]
            anchors = fixed[:, n:n+2]
            raw_score = objective(point[:,None]+innovations[:,1::2], weights)[0].evaluate(fixed/SQRT_POWER, False)
            old_score_error = max(old_score_error, float(abs(raw_score-old_joint[ix]).max()))
            if old_score_error > .001:
                raise ValueError(f"Raw posterior disagrees with archived conditional scores: {old_score_error}")
            banks = {"fixed":fixed}
            decisions = {}
            def choose(tag, bank, score, end=None):
                index = score[:, :end].argmax(1)
                decisions[tag] = (bank, index)
            choose("raw_fixed_joint", "fixed", raw_score)
            choose("raw_fixed_combined", "fixed", old_combo[ix])
            choose("raw_generated40_joint", "fixed", raw_score, n)
            choose("raw_generated40_combined", "fixed", old_combo[ix], n)
            for label, err in alternatives.items():
                obj = objective(point[:,None]+err[:,1::2], weights)[0]
                current = obj.evaluate(fixed/SQRT_POWER, False)
                choose(label+"_fixed_joint", "fixed", current)
                choose(label+"_fixed_combined", "fixed", .5*(current+old_rank[ix]))
                expanded, count = candidate_sets(point,err,weights,anchors)
                assert count == n and expanded.shape == fixed.shape
                banks[label] = expanded
                joint = obj.evaluate(expanded/SQRT_POWER, False)
                _, ranked = conditional_and_rank(x, point, covariance[ix]*gain**2, expanded, weights, ranker)
                combo = .5*(joint+ranked)
                choose(label+"_generated76_joint", label, joint)
                choose(label+"_generated76_combined", label, combo)
                choose(label+"_generated40_joint", label, joint, n)
                choose(label+"_generated40_combined", label, combo, n)
            # All selections and all physical beam banks are fixed before observing send-frame channels.
            truth = route.h[fs].astype(complex)
            for label, bank in banks.items():
                actual = (rate(projections(truth,bank)/route.noise_w)*weights[:,None]).sum(-1)
                scores_out.setdefault(label+"_hindsight76",[]).append(actual.max(1))
                scores_out.setdefault(label+"_hindsight40",[]).append(actual[:,:n].max(1))
            for tag,(label,index) in decisions.items():
                w = banks[label][np.arange(len(fs)), index]
                actual = score_physical(truth,w,weights,route.noise_w)[1]
                beams_out.setdefault(tag,[]).append(w)
                scores_out.setdefault(tag,[]).append(actual)
                indices_out.setdefault(tag,[]).append(index)
        if offset % 156 == 0:
            print(seed, offset, "complete development frames", flush=True)
    assert offset == len(ids)
    results = {tag:aggregate(*ids[:,:2].T,np.concatenate(values)) for tag,values in scores_out.items()}
    for original, archived in (("raw_fixed_joint","union_joint"), ("raw_fixed_combined","union_combined"),
                               ("raw_generated40_joint","new_joint"), ("raw_generated40_combined","new_combined")):
        np.testing.assert_allclose(results[original]["mean_wsr_bit_s_hz"], directions["scores"][archived]["mean_wsr_bit_s_hz"],
                                   atol=.0001, rtol=0)
    control = json.loads((frozen/"strong-control.json").read_bytes())["scores"]["empirical128"]["score"]["map_wsr"]
    pairing = {}
    for tag in results:
        if tag.startswith("raw_") or tag.startswith("fixed_"):
            continue
        _, variant = tag.split("_",1)
        if variant.startswith("hindsight"):
            reference = "fixed_"+variant
        else:
            reference = "raw_"+variant.replace("generated76","fixed")
        pairing[tag] = paired_maps([results[tag]["map_wsr"]], results[reference]["map_wsr"])
    for name, table in (("beams",beams_out), ("wsr",scores_out), ("choices",indices_out)):
        save_npz(out/f"{name}.npz", ids=ids, **{tag:np.concatenate(arr) for tag,arr in table.items()})
    ratio = np.concatenate(ratios)
    write_json(out/"summary.json",dict(protocol="mobile-d2d-sync-variable-history-v1",seed=seed,frames=624,
        maps=8, history=24, errors="Prefix sizes 16..23. Predict observed target using only its prefix; align actual to prefix predictor; transport residual to current row phase. Half-life three backtest frames.",
        variants=METHODS, prior="JointDirections; sample center and inter-link scenario identity held fixed; four-port uncentered local second moment shrunk toward train-fit centered covariance; variance trace ratio clipped to [.25,4].",
        ratio_quantiles=np.quantile(ratio,[.05,.25,.5,.75,.95]).tolist(), scores=results, paired_vs_matched=pairing,
        paired_vs_seed_empirical128={tag:paired_maps([r["map_wsr"]],control) for tag,r in results.items() if "hindsight" not in tag},
        original_raw_score_max_error=old_score_error, fixed_bank_sha256=registered["sha256"],net_sha256=file_digest(netfile),
        source_sha256={p.name:file_digest(p) for p in (Path(__file__),ROOT/"d2d_opt/v3_local_risk.py")},
        seconds=perf_counter()-start))
    print(seed, {tag:round(rec["mean_wsr_bit_s_hz"],5) for tag,rec in results.items()
                 if tag.endswith("combined") and "40" not in tag}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",choices=(0,1,2),default=[0])
    for s in parser.parse_args().seeds: run(s)
