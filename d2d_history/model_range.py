"""Matched Gram-supervised ablation of the hidden-only link-scale readout."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from d2d_beamforming.simulation import file_digest
from d2d_inkling.wsr import wsr_terms
from .data import PROTOCOL_ID, load_routes
from .forecast_encoding import ForecastEncoding
from .model import HistoryConfig, gram_error
from .train import OUT, batch_data, build_model, check_inference, score_dev, write_json


VARIANT = "bounded_log_cross_scale"
S_MIN = 1e-5
S_MAX = 2e5


class LogScaleReadout(nn.Module):
    """Change only a link's scalar scale logit. Preserve its initial value and slope."""
    def __init__(self, linear, old_cap):
        super().__init__()
        self.linear = linear
        # The shared baseline initializes row 0 to zero weights and logit(0.1/2) bias.
        self.z0 = math.log(0.1 / (old_cap - 0.1))
        self.log_min = math.log(S_MIN)
        self.span = math.log(S_MAX / S_MIN)
        fraction = (math.log(0.1) - self.log_min) / self.span
        self.offset = math.log(fraction / (1 - fraction))
        self.slope = (1 - 0.1 / old_cap) / (self.span * fraction * (1 - fraction))

    def log_scale(self, z):
        return self.log_min + self.span * torch.sigmoid(self.offset + self.slope * (z - self.z0))

    def forward(self, tokens):
        raw = self.linear(tokens)
        log_scale = self.log_scale(raw[..., :1])
        # The inherited solver multiplies sigmoid(logit) by 2*S_MAX. This denominator
        # remains >= S_MAX, even at the top of the new range.
        output_logit = log_scale - (2 * S_MAX - log_scale.exp()).log()
        return torch.cat((output_logit, raw[..., 1:]), dim=-1)


def attach_logscale(model):
    h = model.head
    h.link_head = LogScaleReadout(h.link_head, h.scale_max)
    h.scale_max = 2 * S_MAX
    return model


def check_initial_scale(model):
    h = model.head
    linear = h.link_head
    bias = float(linear.bias[0].detach())
    old_cap = h.scale_max
    if torch.count_nonzero(linear.weight[0]) or torch.count_nonzero(h.lambda_head.weight):
        raise ValueError("The control head no longer has constant initial readouts")
    initial_lambda = float((h.lambda_min+(h.lambda_max-h.lambda_min)*h.lambda_head.bias.sigmoid()).detach())
    z = torch.tensor(bias, dtype=torch.float64, requires_grad=True)
    s_old = old_cap * z.sigmoid()
    old_slope = torch.autograd.grad(s_old, z)[0]
    attach_logscale(model)
    log_s = h.link_head.log_scale(z)
    s_new = h.scale_max * (log_s - (h.scale_max-log_s.exp()).log()).sigmoid()
    new_slope = torch.autograd.grad(s_new, z)[0]
    torch.testing.assert_close(s_old, s_new, atol=1e-10, rtol=1e-7)
    torch.testing.assert_close(old_slope, new_slope, atol=1e-10, rtol=1e-7)
    return dict(control_logit=bias, lambda_initial=initial_lambda,
                control_s0=float(s_old.detach()), variant_s0=float(s_new.detach()),
                control_ds_dz=float(old_slope), variant_ds_dz=float(new_slope))


def run(seed, train, dev, steps, k=4, ar=False):
    auxiliary, batch = 8., 16
    cfg = HistoryConfig(k, auxiliary=auxiliary)
    group = f"k{k:02d}" + ("-ar" if ar else "")
    directory = OUT / f"{group}-logscale-frozen-aux8-s{steps}-b16" / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    ref = OUT / f"{group}-frozen-aux8-s{steps}-b16" / f"seed-{seed}"
    # A larger budget may run before its paired raw control finishes, provided its
    # independently registered schedule is present.
    control_cfg = json.loads((ref/"config.json").read_bytes())
    model = build_model(cfg,seed)
    encoding_fields = {}
    if ar:
        encoding_fields["encoding"] = "append_local_complex_ar"
        if control_cfg.get("encoding") != encoding_fields["encoding"]:
            raise ValueError("The matched forecast tokenizer is missing")
        model.tokenizer = ForecastEncoding(model.tokenizer)
    init = check_initial_scale(model)
    keys = np.array([(ri, f) for ri, route in enumerate(train) for f in route.frames], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = steps * batch
    order = np.concatenate([rng.permutation(len(keys)) for _ in range((draws+len(keys)-1)//len(keys))])[:draws]
    schedule = keys[order]
    digest = hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest()
    if digest != control_cfg["schedule_sha256"] or control_cfg["model"] != asdict(cfg):
        raise ValueError("Training draws or control family differ")
    config = dict(control_cfg, head_variant=VARIANT, physical_scale_bounds=[S_MIN,S_MAX],
                  initialization=init, control=str(ref.relative_to(OUT)), variant_sha256=file_digest(Path(__file__)))
    finished = (directory/"metrics.json").is_file() and (directory/"checkpoint.pt").is_file()
    if (directory/"config.json").exists():
        stored = json.loads((directory/"config.json").read_bytes())
        old_source = stored["variant_sha256"]
        archived = OUT.parent / "source-snapshots" / f"{old_source}.zip"
        if finished and archived.exists():
            with ZipFile(archived) as source:
                if hashlib.sha256(source.read("d2d_history/model_range.py")).hexdigest() != old_source:
                    raise ValueError("Archived head source differs from registration")
            config["variant_sha256"] = old_source
        if stored != config:
            raise ValueError("Conflicting range experiment configuration")
    if finished:
        return
    write_json(directory/"config.json",config)
    write_json(directory/"audit.json",check_inference(model,dev[0]))
    params = list(model.tokenizer.parameters()) + list(model.head.parameters())
    opt = torch.optim.AdamW(params, lr=control_cfg["task_lr"], weight_decay=control_cfg["weight_decay"])
    curve, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    start, cost = perf_counter(), 0.
    for step in range(steps+1):
        if step in (0,steps//4,steps//2,steps):
            result = score_dev(model,dev,directory if step==steps else None)
            seen = schedule[:step*batch]
            row = dict(step=step, draws=len(seen), unique_frames=len(np.unique(order[:len(seen)])),
                       unique_routes=len(np.unique(seen[:,0])), unique_maps=len({train[r].map_id for r in np.unique(seen[:,0])}),
                       seconds_training=cost, wall_seconds=perf_counter()-start,
                       preceding_mean_training_loss=float(np.mean(losses)) if losses else None, **result)
            if step==0:
                baseline = json.loads((ref/"curve.json").read_bytes())[0]["wsr"]
                np.testing.assert_allclose(row["wsr"],baseline,atol=5e-4,rtol=0)
            curve.append(row)
            write_json(directory/"curve.json",curve)
            print(directory.parent.name,seed,step,result["wsr"],flush=True)
            losses.clear()
        if step == steps:
            break
        t = perf_counter()
        h,weights,noise,target = batch_data(train,schedule[step*batch:(step+1)*batch],k)
        opt.zero_grad(set_to_none=True)
        w,g = model(h,weights,noise,return_gram=True)
        loss = -wsr_terms(target,w,weights,noise)[1].mean()+auxiliary*gram_error(g,target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,control_cfg["grad_clip"],error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        cost += perf_counter()-t
    temp = directory/"checkpoint.tmp"
    torch.save(dict(tokenizer=model.tokenizer.state_dict(),solver=model.head.state_dict(),adapters={},
                    config=asdict(cfg),head_variant=VARIANT,revision=model.backbone.revision,**encoding_fields),temp)
    temp.replace(directory/"checkpoint.pt")
    write_json(directory/"metrics.json",dict(protocol=PROTOCOL_ID,seed=seed,model=asdict(cfg),head_variant=VARIANT,
               checkpoint_sha256=file_digest(directory/"checkpoint.pt"),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               trainable=sum(p.numel() for p in params), device=torch.cuda.get_device_name(),
               backbone=model.backbone.describe(),**encoding_fields,**curve[-1]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--steps",type=int,choices=(512,4096),default=512)
    parser.add_argument("--k",type=int,choices=(1,4,8,16,24),default=4)
    parser.add_argument("--ar",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train,dev = load_routes("train"),load_routes("dev")
    for seed in args.seeds:
        run(seed,train,dev,args.steps,args.k,args.ar)
