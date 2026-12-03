"""Train, score, and time the variable-history LFM on registered train/dev panels."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from d2d_beamforming.metrics import mean_wsr_by_map, score_physical
from d2d_beamforming.simulation import ROOT, dataset_root, file_digest
from d2d_inkling.wsr import wsr_terms
from .audit import audit_inference
from .data import PROTOCOL_ID, history, load_routes
from .model import HistoryBeamformer, HistoryConfig, gram_error, snapshot_features


OUT = ROOT / "results/history-v1/model"


def write_json(path, body):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def build_model(config, seed):
    torch.manual_seed(seed)
    return HistoryBeamformer(config).cuda().eval()


def predict(model, permitted, weights, noise):
    with torch.inference_mode():
        x = torch.from_numpy(np.array(permitted, ndmin=5, copy=True)).cuda()
        w = torch.from_numpy(np.array(weights, ndmin=2, copy=True)).cuda().float()
        n = torch.tensor([noise], device="cuda")
        return model(x, w, n)[0].cpu().numpy()


def check_inference(model, route):
    k, f = model.config.k, int(route.frames[0])
    beam_fn = lambda obs, weights, noise: predict(model, obs, weights, noise)
    result = audit_inference(beam_fn, route, f, k)
    obs = history(route.h, f, k)
    ordered = torch.from_numpy(obs.copy()).cuda()[None]
    noise = torch.tensor([route.noise_w], device="cuda")
    feat = snapshot_features(ordered, noise)
    mag = (torch.expm1(feat[..., 8:9] * 12) * noise / 1e-4).sqrt()
    rebuilt = torch.complex(feat[..., :4], feat[..., 4:8]) * mag
    torch.testing.assert_close(rebuilt, ordered, rtol=3e-6, atol=2e-11)
    result["recoverable_raw_complex_coefficients"] = obs.size
    inputs = []
    hook = model.backbone.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))
    try:
        original = beam_fn(obs, route.weights, route.noise_w)
        if k > 1:
            reverse = beam_fn(obs[::-1], route.weights, route.noise_w)
            result["reverse_order_max_abs_embedding_change"] = float((inputs[1] - inputs[0]).abs().max())
            result["reverse_order_max_abs_beam_change"] = float(np.max(np.abs(reverse-original)))
            if min(result["reverse_order_max_abs_embedding_change"], result["reverse_order_max_abs_beam_change"]) <= 0:
                raise AssertionError("Ordering of real CSI failed to change backbone input or beam")
        result["actual_backbone_input_shape"] = list(inputs[0].shape)
        result["loaded_backbone"] = model.backbone.describe()
    finally:
        hook.remove()
    return result


def batch_data(routes, keys, k):
    examples = [(routes[int(r)], int(f)) for r, f in keys]
    h = np.stack([history(route.h, f, k) for route, f in examples])
    weights = np.stack([r.weights for r, _ in examples]).astype(np.float32)
    noise = np.asarray([r.noise_w for r, _ in examples], dtype=np.float32)
    target = np.stack([r.h[f] for r, f in examples])
    return tuple(torch.from_numpy(arr).cuda() for arr in (h, weights, noise, target))


def score_dev(model, routes, directory=None):
    model.eval()
    rows, beams, scores, reused, route_scores, first_scores = [], [], [], [], {}, {}
    gram_sum, gram_count = 0., 0
    with torch.inference_mode():
        for ri, route in enumerate(routes):
            chunks = []
            for frames in np.array_split(route.frames, (len(route.frames) + 15) // 16):
                batch = [(ri, f) for f in frames]
                h, weights, noise, target = batch_data(routes, batch, model.config.k)
                w, gram = model(h, weights, noise, return_gram=True)
                chunks.append(w.cpu().numpy())
                valid = ((target.abs().square().sum(-1)>0)
                         & ~torch.eye(8, device=target.device, dtype=torch.bool)).sum().item()
                gram_sum += float(gram_error(gram, target)) * valid
                gram_count += valid
            w = np.concatenate(chunks)
            real = route.h[route.frames]
            score = score_physical(real, w, route.weights, route.noise_w)[1]
            first = score_physical(real, np.broadcast_to(w[:1], w.shape), route.weights, route.noise_w)[1]
            route_scores[route.map_id, route.route_id] = score.mean()
            first_scores[route.map_id, route.route_id] = first.mean()
            rows.extend((route.map_id, route.route_id, f) for f in route.frames)
            beams.append(w)
            scores.extend(score)
            reused.extend(first)
    ids = np.asarray(rows)
    if directory:
        temp = directory / "frames.tmp.npz"
        np.savez_compressed(temp, map_id=ids[:, 0], route=ids[:, 1], send_frame=ids[:, 2],
                            beam=np.concatenate(beams), wsr=scores, first_wsr=reused)
        temp.replace(directory / "frames.npz")
    by_map = lambda route_values: {
        str(m): float(np.mean([v for (i,_),v in route_values.items() if i==m])) for m in sorted(set(ids[:, 0]))
    }
    return dict(wsr=mean_wsr_by_map(route_scores), first_wsr=mean_wsr_by_map(first_scores),
                map_wsr=by_map(route_scores), map_first_wsr=by_map(first_scores),
                cross_unit_gram_mse=gram_sum/max(1,gram_count), frames=len(rows))


def train_one(args, k, seed, train, dev):
    config = HistoryConfig(k, args.adapter, args.auxiliary)
    directory = OUT / f"k{k:02d}-{args.adapter}-aux{args.auxiliary:g}-s{args.steps}-b{args.batch}" / f"seed-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    keys = np.array([(ri, f) for ri, route in enumerate(train) for f in route.frames], dtype=np.int64)
    draws = args.steps * args.batch
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(len(keys)) for _ in range((draws+len(keys)-1)//len(keys))])[:draws]
    schedule = keys[order]
    registration = dict(protocol=PROTOCOL_ID, model=asdict(config), seed=seed, steps=args.steps,
                        batch=args.batch, optimizer="AdamW", task_lr=0.0003, lora_lr=0.0001,
                        weight_decay=0.01, grad_clip=1, sampling="permuted full train panel, without replacement per epoch",
                        schedule_sha256=hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest(),
                        train_frames=len(keys), data_root=str(dataset_root()), source_sha256={
                            name: file_digest(Path(__file__).with_name(name)) for name in ("train.py","model.py")})
    cfg_file = directory / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_bytes()) != registration:
        raise ValueError(f"Existing run configuration differs: {cfg_file}")
    if (directory / "metrics.json").exists() and (directory / "checkpoint.pt").is_file():
        print("Already completed", directory, flush=True)
        return
    write_json(cfg_file, registration)
    model = build_model(config, seed)
    write_json(directory / "audit.json", check_inference(model, dev[0]))
    parameters = list(model.tokenizer.parameters()) + list(model.head.parameters())
    groups = [dict(params=parameters, lr=registration["task_lr"])]
    if config.adapter == "lora":
        groups.append(dict(params=list(model.backbone.lora_parameters()), lr=registration["lora_lr"]))
    optimizer = torch.optim.AdamW(groups, weight_decay=registration["weight_decay"])
    curve = []
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    train_seconds, interval_loss = 0., []
    marks = {0, args.steps, args.steps//4, args.steps//2}
    for step in range(args.steps+1):
        if step in marks:
            final = step == args.steps
            dev_result = score_dev(model, dev, directory if final else None)
            seen = schedule[:step*args.batch]
            row = dict(step=step, draws=len(seen), unique_frames=len(np.unique(order[:len(seen)])),
                       unique_routes=len(np.unique(seen[:,0])),
                       unique_maps=len({train[r].map_id for r in np.unique(seen[:,0])}),
                       seconds_training=train_seconds, wall_seconds=perf_counter()-start,
                       preceding_mean_training_loss=float(np.mean(interval_loss)) if interval_loss else None,
                       **dev_result)
            curve.append(row)
            write_json(directory / "curve.json", curve)
            print(directory.parent.name, seed, step, round(row["wsr"],4), round(train_seconds,1), flush=True)
            interval_loss.clear()
            if final:
                break
        t = perf_counter()
        h, weights, noise, target = batch_data(train, schedule[step*args.batch:(step+1)*args.batch], k)
        optimizer.zero_grad(set_to_none=True)
        if config.auxiliary:
            w, g = model(h, weights, noise, return_gram=True)
            extra = config.auxiliary * gram_error(g, target)
        else:
            w, extra = model(h, weights, noise), 0
        _, rate = wsr_terms(target, w, weights, noise)
        loss = -rate.mean() + extra
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for group in groups for p in group["params"]), 1., error_if_nonfinite=True)
        optimizer.step()
        interval_loss.append(float(loss.detach()))
        train_seconds += perf_counter()-t
    temp = directory / "checkpoint.tmp"
    torch.save(dict(tokenizer=model.tokenizer.state_dict(), solver=model.head.state_dict(),
                    adapters=model.backbone.adapter_state_dict(), config=asdict(config),
                    revision=model.backbone.revision), temp)
    temp.replace(directory / "checkpoint.pt")
    write_json(directory / "metrics.json", dict(protocol=PROTOCOL_ID, seed=seed, model=asdict(config),
                 backbone=model.backbone.describe(), device=torch.cuda.get_device_name(),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), trainable=sum(p.numel() for group in groups for p in group["params"]),
                 checkpoint_sha256=file_digest(directory/"checkpoint.pt"), **curve[-1]))


def restore(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(HistoryConfig(**payload["config"]), 0)
    if model.backbone.revision != payload["revision"]:
        raise ValueError("Checkpoint revision differs from pretrained backbone")
    model.tokenizer.load_state_dict(payload["tokenizer"])
    model.head.load_state_dict(payload["solver"])
    if payload["adapters"]:
        model.backbone.load_adapter_state_dict(payload["adapters"])
    return model


def time_model(path, routes):
    model = restore(path)
    k = model.config.k
    route = routes[0]
    for _ in range(24):
        predict(model, history(route.h, route.frames[0], k), route.weights, route.noise_w)
    ms = []
    for route in routes:
        for frame in route.frames:
            start = perf_counter()
            predict(model, history(route.h,frame,k), route.weights, route.noise_w)
            ms.append((perf_counter()-start)*1000)
    p50, p95, p99 = np.percentile(ms, [50,95,99])
    result = dict(protocol=PROTOCOL_ID, hardware=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  scope="CPU history copy and pack, transfer, full backbone, solve, CPU beam ready",
                  batch_size=1, warmups=24, frames=len(ms), p50_ms=p50, p95_ms=p95, p99_ms=p99,
                  on_time_rate=float(np.mean(np.array(ms)<=12)), samples_ms=ms)
    write_json(path.parent/"latency.json", result)
    print({k:v for k,v in result.items() if k!="samples_ms"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", default=[1,4,8,16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--adapter", choices=["frozen","lora"], default="frozen")
    parser.add_argument("--auxiliary", type=float, default=0.)
    parser.add_argument("--latency", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or args.steps<1 or args.batch<1:
        raise ValueError("CUDA, a positive batch size and training budget are required")
    dev = load_routes("dev")
    if args.latency:
        time_model(args.latency, dev)
        return
    train = load_routes("train")
    for seed in args.seeds:
        for k in args.k:
            train_one(args,k,seed,train,dev)


if __name__ == "__main__":
    main()
