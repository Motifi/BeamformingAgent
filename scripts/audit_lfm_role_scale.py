"""Measure fixed link roles vs numeric CSI before training and in archived LFM runs.

Run from the project root with python -m scripts.audit_lfm_role_scale.
"""
import argparse
from dataclasses import replace
import json

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from d2d_inkling.data import RouteTrajectory
from d2d_inkling.schema import ModelConfig, ROOT, panel
from d2d_inkling.tokenizer import EventTokenizer, collate_frames


EXPERIMENT = ROOT / "results/lfm2-230m"
RUN = EXPERIMENT / "runs/pilot-s0"
STAGES = ("stage1-frozen-backbone", "stage2-lora")
SEND_FRAMES = [25, 31, 37, 44, 50, 56, 60, 63]


@torch.inference_mode()
def token_stats(tokenizer, batches):
    contents = []
    handle = tokenizer.link_mlp.register_forward_hook(lambda module, args, out: contents.append(out))
    cosines = []
    try:
        for batch in batches:
            tokens = tokenizer(batch)[:, :64]
            contents[-1] = torch.where(batch["observed"].unsqueeze(-1), contents[-1],
                                       tokenizer.missing_link)
            cosines.append(cosine_similarity(tokens, tokens[:1], dim=-1))
    finally:
        handle.remove()
    direct = torch.eye(8, dtype=torch.long)
    roles = (tokenizer.rx_role_embed.weight[:, None] + tokenizer.tx_role_embed.weight[None, :]
             + tokenizer.direct_cross_embed(direct))
    content_rms = torch.cat(contents).square().mean().sqrt().item()
    role_rms = roles.square().mean().sqrt().item()
    cosines = torch.stack(cosines)
    return dict(csi_content_rms=content_rms, static_role_rms=role_rms,
                role_to_content_rms=role_rms / content_rms,
                link_token_cosine_to_route_first=float(cosines.mean()),
                link_token_cosine_excluding_first=float(cosines[:, 1:].mean()))


def dev_overlap(stage):
    path = EXPERIMENT / "score" / f"pilot-s0-{stage}" / "beam-records-dev.npz"
    similarities = []
    with np.load(path) as records:
        maps, routes = records["map_id"], records["route"]
        frames, beams = records["send_frame"], records["beam"]
        for m, r in zip(*np.unique(np.stack((maps, routes)), axis=1)):
            idx = np.flatnonzero((maps == m) & (routes == r))
            w = beams[idx[np.argsort(frames[idx])]].astype(np.complex128)
            w /= np.linalg.norm(w, axis=-1, keepdims=True)
            similarities.append(np.abs((w[0].conj() * w[1:]).sum(-1)) ** 2)
    values = np.stack(similarities)
    return dict(compared_tx_beams=values.size, mean_squared_overlap=float(values.mean()),
                median_squared_overlap=float(np.median(values)))


def audit():
    entries = panel("train").entries[::40]
    batches = []
    for _, _, path in entries:
        with RouteTrajectory(ROOT / path) as route:
            batches.append(collate_frames([route.frame_input(f - 1) for f in SEND_FRAMES]))
    variants, beams = {}, {}
    for stage in STAGES:
        payload = torch.load(RUN / f"checkpoint-{stage}.pt", map_location="cpu", weights_only=True)
        config = ModelConfig(**payload["model_config"])
        fitted = EventTokenizer(config)
        fitted.load_state_dict(payload["task"]["tokenizer"])
        variants[stage] = token_stats(fitted, batches)
        beams[stage] = dev_overlap(stage)
        if stage == STAGES[0]:
            for scale in (None, 0.02):
                torch.manual_seed(0)
                fresh = EventTokenizer(replace(config, role_init_scale=scale))
                fresh.standardizer.load_state_dict(fitted.standardizer.state_dict())
                variants[f"fresh_scale_{scale}"] = token_stats(fresh, batches)
    return dict(train_routes=[[m, r] for m, r, _ in entries], send_frames=SEND_FRAMES,
                pilot_contract="Archived default K4 slots with preceding sample for differences.",
                fresh_init="Independently seeded tokenizer (0), archived train-set standardization.",
                token_cosine="Same canonical link slot compared to its route's first sampled frame.",
                token_measurements=variants, archived_dev_overlap_excluding_first=beams,
                beam_overlap="Same original Tx vs its route's first beam; phase-invariant squared overlap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = json.dumps(audit(), indent=2, allow_nan=False)
    print(report)
    if args.write_results:
        target = EXPERIMENT / "diagnostics/role-initialization.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report + "\n", encoding="utf-8")
