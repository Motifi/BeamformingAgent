"""Two-stage training: frozen-backbone task modules first, then joint QLoRA.

Sampling follows map -> trajectory -> valid decision frame. The main loss is the
negative real WSR on the send frame. Every logged configuration is reproducible
from a checkpoint that stores the base revision, config, task modules, adapters,
standardization statistics and the random seed.
"""
import json
import time
from collections import OrderedDict
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from d2d_beamforming.simulation import panel

from .backbone import build_backbone
from .model import InklingBeamformer, save_checkpoint
from .schema import (
    ROOT,
    canonical_channel,
    ModelConfig,
    TrainConfig,
)


def load_splits() -> dict:
    return json.loads((ROOT / "protocol/splits.json").read_bytes())


class TrajectoryPool:
    """Lazily-opened routes plus the list of valid decision frames per route."""

    def __init__(self, entries, first_decision: int, last_decision: int,
                 k_events: int = 4, cache_size: int = 12):
        self.entries = list(entries)  # (map, route, path)
        self.first, self.last = first_decision, last_decision
        self.k_events = int(k_events)
        self.cache_size = int(cache_size)
        self.frames = list(range(first_decision, last_decision + 1))
        self._cache: OrderedDict[tuple, object] = OrderedDict()
        self.sampled_frames: set[tuple[int, int, int]] = set()
        self.draws = 0

    def __len__(self):
        return len(self.entries) * len(self.frames)

    def trajectory(self, index: int):
        key = self.entries[index]
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        from .data import RouteTrajectory

        traj = RouteTrajectory(key[2])
        self._cache[key] = traj
        while len(self._cache) > self.cache_size:
            _, evicted = self._cache.popitem(last=False)
            evicted.close()
        return traj

    def sample(self, rng: np.random.Generator):
        route = int(rng.integers(0, len(self.entries)))
        decision = int(self.frames[int(rng.integers(0, len(self.frames)))])
        m, r, _ = self.entries[route]
        self.sampled_frames.add((m, r, decision + 1))
        self.draws += 1
        return self.trajectory(route), decision

    def exposure(self):
        return dict(sampled_frames=self.draws, unique_frames=len(self.sampled_frames),
                    unique_routes=len({(m, r) for m, r, _ in self.sampled_frames}),
                    unique_maps=len({m for m, _, _ in self.sampled_frames}))

    def iter_all(self):
        for route in range(len(self.entries)):
            traj = self.trajectory(route)
            for decision in self.frames:
                yield route, decision, traj


def nested_train_maps(entries, count):
    """Select a fixed nested subset balanced over four quantiles of the registered IDs."""
    maps = sorted({m for m, _, _ in entries})
    if count < 1 or count > len(maps):
        raise ValueError(f"Requested {count} training maps; the registered range is 1..{len(maps)}")
    rng = np.random.default_rng(0)
    strata = [rng.permutation(group).tolist() for group in np.array_split(maps, 4)]
    order = [m for block in zip_longest(*strata) for m in block if m is not None]
    return set(order[:count])


def build_pools(cfg: TrainConfig, k_events: int = 4):
    registered_train = panel("train").entries
    train_maps = nested_train_maps(registered_train, cfg.maps_train)
    train = TrajectoryPool([(m, r, ROOT / p) for m, r, p in registered_train if m in train_maps],
                           cfg.first_decision, cfg.last_decision, k_events)
    dev = TrajectoryPool([(m, r, ROOT / p) for m, r, p in panel("dev").entries if m in cfg.dev_maps],
                         cfg.first_decision, cfg.last_decision, k_events)
    return train, dev


def fit_standardizer(model: InklingBeamformer, pool: TrajectoryPool, progress_every: int = 40):
    """Fit tokenizer normalization on TRAIN-set valid events only."""
    standardizer = model.tokenizer.standardizer
    standardizer.reset()
    total = 0
    for route, decision, traj in pool.iter_all():
        frame = traj.frame_input(decision, pool.k_events)
        standardizer.fit(frame.events, frame.valid)
        total += 1
        if progress_every and total % progress_every == 0:
            print(f"  standardizer fit {total}/{len(pool)} frames", flush=True)
    standardizer.finalize()
    return total


def make_model(model_config: ModelConfig, seed: int, stub: bool,
               backbone_name: str = "inkling") -> InklingBeamformer:
    torch.manual_seed(seed)
    backbone = build_backbone(stub, backbone_name)
    if backbone_name != "inkling":
        model_config = replace(model_config, hidden=backbone.hidden, lora_layers=backbone.lora_layers)
    model = InklingBeamformer(model_config, backbone)
    model.eval()
    return model


def _clip_and_step(loss, optimizer, model, clip: float):
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for g in optimizer.param_groups for p in g["params"]], clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(grad_norm)


def evaluate(model: InklingBeamformer, pool: TrajectoryPool, device, max_frames: int | None = None,
             *, full_summary: bool = False):
    """Use the same physical scorer and route/map averaging as independent scoring."""
    from .score import score_panel

    summary = score_panel(model, pool.entries, pool.first + 1, pool.last + 1,
                          batch_size=4, max_frames=max_frames)
    if full_summary:
        return summary
    return (summary["mean_wsr_bit_s_hz"], summary["frame_wsr_std_bit_s_hz"],
            summary["frames"], summary["fallbacks"])


def write_curve(path, history):
    """Publish a complete curve after each checkpoint so a partial run stays inspectable."""
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(history, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(cfg: TrainConfig, model_config: ModelConfig, out_dir: str | Path,
          stub: bool = False, quick: bool = False, resume: str | Path | None = None,
          backbone_name: str = "inkling", *, standardizer_cache: dict | None = None,
          stage2_adapters: bool = True):
    """Set stage2_adapters=False to keep the backbone frozen for the same second-stage steps."""
    from .optimizers import build_optimizer

    if min(cfg.batch_frames, cfg.eval_steps, cfg.log_every) < 1:
        raise ValueError("Training requires positive batch size, evaluation interval and logging interval")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (torch.cuda.is_available() and not stub) else "cpu")
    model = make_model(model_config, cfg.seed, stub, backbone_name)
    model_config = model.config
    # Task modules share one device with the decoder layers; the real backbone is
    # already placed by device_map (its unused embedding may be CPU-offloaded or
    # on meta, so model.to() over the whole backbone would be wrong).
    model.tokenizer.to(device)
    model.solver.to(device)
    rng = np.random.default_rng(cfg.seed)

    train_pool, dev_pool = build_pools(cfg, model_config.k_events)
    if quick:
        train_pool.entries = train_pool.entries[:8]
        dev_pool.entries = dev_pool.entries[:2]
        stage1_steps = cfg.quick_check_steps
        stage2_steps = min(cfg.stage2_steps, max(4, stage1_steps // 4))
        eval_steps = max(8, stage1_steps // 4)
    else:
        stage1_steps, stage2_steps, eval_steps = cfg.stage1_steps, cfg.stage2_steps, cfg.eval_steps

    started = time.perf_counter()
    stats_key = (tuple(train_pool.entries), train_pool.first, train_pool.last, train_pool.k_events)
    reused = standardizer_cache is not None and stats_key in standardizer_cache
    if reused:
        model.tokenizer.standardizer.load_state_dict(standardizer_cache[stats_key])
        n = len(train_pool)
    else:
        n = fit_standardizer(model, train_pool, progress_every=0 if quick else 320)
        if standardizer_cache is not None:
            standardizer_cache[stats_key] = {name: value.detach().to("cpu", copy=True)
                                            for name, value in model.tokenizer.standardizer.state_dict().items()}
    stats_action = "reused" if reused else "fit"
    print(f"standardizer {stats_action} on {n} train frames in {time.perf_counter() - started:.1f}s", flush=True)

    history = []
    registered_dev = panel("dev")
    full_dev = (not quick and len(dev_pool.entries) == len(registered_dev.entries)
                and (dev_pool.first + 1, dev_pool.last + 1) == (registered_dev.first_frame, registered_dev.last_frame))
    curve = dict(seed=cfg.seed, backbone=model.backbone.name, base_revision=model.backbone.revision,
                 stage2_adapters=stage2_adapters,
                 model_config=model.config.to_dict(), train_config=cfg.to_dict(),
                 training_maps=sorted({m for m, _, _ in train_pool.entries}),
                 standardizer_frames=n, standardizer_source=stats_action, available_train_frames=len(train_pool),
                 dev_panel=registered_dev.id, dev_scope="full" if full_dev else "subset",
                 registered_dev_frames=registered_dev.scored_frames, optimizers={}, evaluations=[])
    total_steps = 0
    second_stage = "stage2-qlora" if backbone_name == "inkling" else "stage2-lora"
    if not stage2_adapters:
        second_stage = "stage2-frozen-backbone"
    for stage, steps in (("stage1-frozen-backbone", stage1_steps), (second_stage, stage2_steps)):
        if steps <= 0:
            continue
        use_adapters = False
        if stage == second_stage and stage2_adapters:
            attach = getattr(model.backbone, "attach_lora", None)
            if attach is None:
                if not stub:
                    raise AttributeError("backbone does not support QLoRA adapters")
                print("stage2 skipped: stub backbone carries no adapters; continuing task-module training",
                      flush=True)
            else:
                attached = attach(model_config)
                print(f"attached {attached} adapters on layers {model_config.lora_layers}", flush=True)
                use_adapters = True
        optimizer = build_optimizer(model, cfg, use_adapters=use_adapters)
        curve["optimizers"][stage] = optimizer.describe()
        model.train()
        for step in range(1, steps + 1):
            frames, labels = [], []
            for _ in range(cfg.batch_frames):
                traj, decision = train_pool.sample(rng)
                frames.append(traj.frame_input(decision, train_pool.k_events))
                labels.append(traj.frame_label(decision + 1))
            batch = model.collate(frames)
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            h = torch.stack([torch.from_numpy(canonical_channel(l, f.order))
                            for f, l in zip(frames, labels)]).to(device)
            noise = torch.tensor([label.noise_w for label in labels], dtype=torch.float64, device=device)
            loss, diag = model.loss(batch, h, noise)
            grad_norm = _clip_and_step(loss, optimizer, model, cfg.grad_clip)
            total_steps += 1
            history.append(dict(stage=stage, step=step, loss=float(loss.detach()),
                                grad_norm=grad_norm,
                                fallback=int(diag["fallback_directions"]),
                                cond=float(np.median(
                                    diag["condition_numbers"].detach().cpu().numpy()))))
            if step % cfg.log_every == 0 or step == steps:
                print(f"{stage} step {step}/{steps}  WSR {-history[-1]['loss']:.4f} bit/s/Hz  "
                      f"grad {grad_norm:.3g}  cond {history[-1]['cond']:.3g}  "
                      f"fallback {sum(h['fallback'] for h in history[-cfg.log_every:]):d}", flush=True)
            if step % eval_steps == 0 or step == steps:
                dev = evaluate(model, dev_pool, device, max_frames=8 if quick else None, full_summary=True)
                wsr = dev["mean_wsr_bit_s_hz"]
                first = dev["first_beam_wsr_bit_s_hz"]
                exposure = train_pool.exposure()
                print(f"  dev WSR {wsr:.4f}, route-first {first:.4f}, over {dev['frames']} frames "
                      f"(fallback {dev['fallbacks']}); {exposure['unique_frames']} distinct train frames", flush=True)
                suffix = "" if step == steps else f"-step{step}"
                checkpoint = out_dir / f"checkpoint-{stage}{suffix}.pt"
                save_checkpoint(checkpoint, model, dict(seed=cfg.seed, stage=stage, steps=step,
                                                        stage2_adapters=stage2_adapters,
                                                        train_config=cfg.to_dict(), exposure=exposure))
                curve["evaluations"].append(dict(stage=stage, step=step, total_steps=total_steps,
                                                 checkpoint=checkpoint.name, exposure=exposure, dev=dev))
                write_curve(out_dir / "train-curve.json", curve)
                model.train()
        print(f"saved {out_dir / f'checkpoint-{stage}.pt'}", flush=True)

    save_checkpoint(out_dir / "checkpoint-final.pt", model, dict(
        seed=cfg.seed, stage="final", stage2_adapters=stage2_adapters, train_config=cfg.to_dict()))
    summary = dict(backbone=model.backbone.name, base_revision=model.backbone.revision,
                   stage2_adapters=stage2_adapters,
                   frames=len(train_pool), stage1_steps=stage1_steps, stage2_steps=stage2_steps,
                   exposure=train_pool.exposure(), curve_file="train-curve.json",
                   final_train_wsr=-history[-1]["loss"], elapsed_s=time.perf_counter() - started,
                   history=history[-cfg.log_every:])
    (out_dir / "train-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"training done in {summary['elapsed_s']:.1f}s; last train WSR {summary['final_train_wsr']:.4f}",
          flush=True)
    return model, summary
