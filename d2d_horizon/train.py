"""Task-specific training of the Inkling beamformer for the CSI-age round.

Two locked configurations, both started from the fixed NF4 pretrained backbone
with newly initialised tokenizer / solver head (repository convention):

``perfect``
    Group 1. Every training sample packs the exact send-frame channel ``H[f]``
    into a single noise-free CSI event (age zero, history slots masked). The
    model learns the solver task with no stale-CSI modelling.

``aged``
    Group 2. Every training sample draws a scheduling lead ``lead ~ U{1,2,4,8}``
    and packs the four newest delivered pilot observations at ``d = f - lead``,
    with ``AGE`` measured at the send frame ``f``. One locked checkpoint is
    scored at all four leads.

The step budget is fixed before training starts; the last checkpoint of the
stage is the locked one (no cherry-picking on the development panel).
Checkpoints are resumable: ``checkpoint-<stage>-<steps>.pt`` stores the task
modules, QLoRA adapters, standardization statistics, seed, RNG state and step
counter, and a sibling ``.optim.pt`` file stores the optimizer state.
"""
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from d2d_inkling.model import InklingBeamformer, save_checkpoint
from d2d_inkling.schema import (
    INKLING_REVISION,
    K_EVENTS,
    FrameLabel,
    ModelConfig,
    canonical_channel,
)
from d2d_inkling.wsr import wsr_terms

from .features import aged_input, perfect_input
from .panel import LEADS, RouteView, load_truth, observation_window, perfect_window, train_routes

TASKS = ("perfect", "aged")
FIRST_SEND = 25          # repository decision frames 24..62 -> send frames 25..63
LAST_SEND = 63


def canonical_label_tensor(truth_row, noise_w, order):
    label = FrameLabel(h=np.asarray(truth_row, dtype=np.complex64), noise_w=float(noise_w),
                       weights=np.zeros(8, np.float32))
    return torch.from_numpy(np.ascontiguousarray(canonical_channel(label, order)))


class SampleBuilder:
    """Causal training samples of one task, built from whitelisted route inputs."""

    def __init__(self, task: str, k_events: int = K_EVENTS, routes=None):
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}")
        self.task = task
        self.k_events = int(k_events)
        self.routes = list(train_routes() if routes is None else routes)
        self._cache = OrderedDict()
        self.frames = np.arange(FIRST_SEND, LAST_SEND + 1)

    def _route(self, index):
        path = self.routes[index][2]
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        view = RouteView.load(path)
        truth = load_truth(path)
        self._cache[path] = (view, truth)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)
        return view, truth

    def build(self, index: int, frame: int, lead: int = 1):
        """(FrameInput, canonical true channel [8,8,4], noise_w)."""
        view, truth = self._route(index)
        if self.task == "perfect":
            window = perfect_window(view, frame, truth[frame], frame)
            frame_input = perfect_input(window, self.k_events)
        else:
            window = observation_window(view, frame, lead, self.k_events)
            frame_input = aged_input(window, self.k_events)
        return frame_input, canonical_label_tensor(truth[frame], view.noise_w, frame_input.order), view.noise_w


def fit_standardizer(model: InklingBeamformer, builder: SampleBuilder, rng, max_frames: int,
                     progress_every: int = 200):
    """Fit tokenizer normalization on TRAIN samples of the same task distribution."""
    standardizer = model.tokenizer.standardizer
    standardizer.reset()
    total = 0
    started = time.perf_counter()
    frames = builder.frames[rng.permutation(len(builder.frames))]
    while total < max_frames:
        for index in range(len(builder.routes)):
            for turn, frame in enumerate(frames):
                if total >= max_frames:
                    break
                lead = int(LEADS[turn % len(LEADS)]) if builder.task == "aged" else 1
                frame_input, _h, _noise = builder.build(index, int(frame), lead)
                standardizer.fit(frame_input.events, frame_input.valid)
                total += 1
                if progress_every and total % progress_every == 0:
                    print(f"  standardizer {total}/{max_frames} frames", flush=True)
            if total >= max_frames:
                break
    standardizer.finalize()
    return total, time.perf_counter() - started


def device_map_for(offload_layers: int = 0):
    """Backbone placement: embeddings on CPU, the first N decoder layers offloaded.

    The GPU has 16 GiB and the NF4 backbone alone needs ~13 GiB; freeing one or
    two decoder layers keeps headroom for the display driver and other desktop
    applications under concurrent load. Controlled by
    ``D2D_HORIZON_OFFLOAD_LAYERS`` so every entry point shares one setting.
    """
    if offload_layers is None:
        offload_layers = int(os.environ.get("D2D_HORIZON_OFFLOAD_LAYERS", "0") or 0)
    n = int(offload_layers)
    if n <= 0:
        return None
    placement = {"embed_tokens": "cpu"}
    for index in range(24):
        placement[f"model.layers.{index}"] = "cpu" if index < n else 0
    placement[""] = 0
    return placement


def make_model(model_config: ModelConfig, seed: int, stub: bool, offload_layers=None):
    torch.manual_seed(seed)
    if stub:
        from d2d_inkling.backbone import BackboneStub

        backbone = BackboneStub()
    else:
        from d2d_inkling.backbone import InklingBackbone

        backbone = InklingBackbone.load(device_map=device_map_for(offload_layers))
    return InklingBeamformer(model_config, backbone)


def _device(stub):
    return torch.device("cuda" if (torch.cuda.is_available() and not stub) else "cpu")


def _save(out_dir, tag, model, metadata, optimizer, state, rng):
    path = out_dir / f"checkpoint-{tag}.pt"
    save_checkpoint(path, model, dict(metadata, train_state=dict(
        **state, rng_state=rng.bit_generator.state, standardizer_fitted=True)))
    if optimizer is not None:
        torch.save({"optimizer": optimizer.state_dict(), "state": dict(**state, rng_state=rng.bit_generator.state)},
                   path.with_suffix(".optim.pt"))
    return path


def train(task: str, out_dir, cfg: dict, model_config: ModelConfig, stub: bool = False,
          resume: str | Path | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(stub)
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    model = make_model(model_config, seed, stub)
    model.tokenizer.to(device)
    model.solver.to(device)
    routes = train_routes()
    if cfg.get("maps"):
        keep = set()
        for map_id, _route, _path in routes:
            keep.add(int(map_id))
        routes = [row for row in routes if int(row[0]) in sorted(keep)[: int(cfg["maps"])]]
    builder = SampleBuilder(task, model_config.k_events, routes)
    state = dict(step1=0, step2=0)

    if resume:
        payload = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_task_state(payload["task"])
        if payload.get("adapters"):
            attach = getattr(model.backbone, "attach_lora", None)
            if attach is None:
                raise AttributeError("checkpoint carries adapters but the backbone cannot hold them")
            attach(model_config)
            model.load_adapter_state(payload["adapters"])
        saved = payload.get("metadata", {}).get("train_state", {})
        state.update({k: saved.get(k, state[k]) for k in ("step1", "step2")})
        if "rng_state" in saved:
            rng.bit_generator.state = saved["rng_state"]
        print(f"resumed {resume} at stage1={state['step1']} stage2={state['step2']}", flush=True)

    if resume is None:
        n_fit, fit_s = fit_standardizer(model, builder, rng, int(cfg["standardizer_frames"]),
                                        progress_every=int(cfg.get("log_every", 200)))
        print(f"standardizer fit on {n_fit} train frames in {fit_s:.1f}s", flush=True)

    logs = (out_dir / "train-log.jsonl").open("a", encoding="utf-8")
    history = []
    started = time.perf_counter()
    optimizer = None
    for stage, steps in (("stage1-frozen-backbone", int(cfg["stage1_steps"])),
                         ("stage2-qlora", int(cfg["stage2_steps"]))):
        begin = state["step1"] if stage.startswith("stage1") else state["step2"]
        if steps <= begin:
            continue
        if stage.startswith("stage2"):
            attach = getattr(model.backbone, "attach_lora", None)
            if attach is None:
                print("stage2 skipped: backbone cannot carry QLoRA adapters", flush=True)
                continue
            if not model.adapter_state():
                count = attach(model_config)
                print(f"attached {count} QLoRA adapters on layers {model_config.lora_layers}",
                      flush=True)
            optimizer = torch.optim.AdamW(
                [{"params": model.task_parameters(), "lr": cfg["task_lr"]},
                 {"params": model.lora_parameters(), "lr": cfg["lora_lr"]}],
                weight_decay=cfg["weight_decay"])
        elif optimizer is None:
            optimizer = torch.optim.AdamW(model.task_parameters(), lr=cfg["task_lr"],
                                          weight_decay=cfg["weight_decay"])
        optim_path = Path(resume).with_suffix(".optim.pt") if resume else None
        if optim_path is not None and optim_path.exists() and begin > 0:
            saved = torch.load(optim_path, map_location="cpu", weights_only=False)
            try:
                optimizer.load_state_dict(saved["optimizer"])
                print(f"restored optimizer state from {optim_path.name}", flush=True)
            except (KeyError, ValueError) as exc:
                print(f"optimizer state not restored ({exc})", flush=True)
        model.train()
        for step in range(begin + 1, steps + 1):
            frames, labels = [], []
            for _ in range(int(cfg["batch_frames"])):
                index = int(rng.integers(0, len(builder.routes)))
                frame = int(builder.frames[int(rng.integers(0, len(builder.frames)))])
                lead = int(rng.choice(LEADS)) if task == "aged" else 1
                fi, h, noise = builder.build(index, frame, lead)
                frames.append(fi)
                labels.append((h, noise))
            batch = model.collate(frames)
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            batch["swap_groups"] = frames[0].swap_groups if len(frames) == 1 else ()
            h = torch.stack([labels[i][0] for i in range(len(frames))]).to(device)
            loss, diag = model.loss(batch, h, float(labels[0][1]))
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], cfg["grad_clip"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = dict(stage=stage, step=step, wsr=float(-loss.detach()), grad_norm=float(grad_norm),
                          fallback=int(diag.get("fallback_directions", 0)),
                          cond=float(np.median(diag["condition_numbers"].detach().cpu().numpy())),
                          elapsed_s=round(time.perf_counter() - started, 1))
            history.append(record)
            logs.write(json.dumps(record) + "\n")
            logs.flush()
            if step % int(cfg["log_every"]) == 0 or step == steps:
                print(f"{stage} step {step}/{steps}  train WSR {record['wsr']:.4f}  "
                      f"grad {record['grad_norm']:.3g}  cond {record['cond']:.3g}  "
                      f"fallback {record['fallback']}  t {record['elapsed_s']:.0f}s", flush=True)
            if int(cfg["save_every"]) and (step % int(cfg["save_every"]) == 0 or step == steps):
                if stage.startswith("stage1"):
                    state["step1"] = step
                else:
                    state["step2"] = step
                path = _save(out_dir, f"{stage}-{step:04d}", model, dict(
                    task=task, seed=seed, base_revision=INKLING_REVISION,
                    model_config=model_config.to_dict(), config=cfg, stage=stage,
                    step1=state["step1"], step2=state["step2"],
                    routes=len(builder.routes), history=history[-50:]), optimizer, state, rng)
                print(f"  saved {path.name}", flush=True)
        if stage.startswith("stage1"):
            state["step1"] = steps
        else:
            state["step2"] = steps
        path = _save(out_dir, f"{stage}-final", model, dict(
            task=task, seed=seed, base_revision=INKLING_REVISION,
            model_config=model_config.to_dict(), config=cfg, stage=stage,
            step1=state["step1"], step2=state["step2"], routes=len(builder.routes),
            history=history[-50:]), optimizer, state, rng)
        print(f"saved {path.name}", flush=True)
    logs.close()
    summary = dict(task=task, seed=seed, routes=len(builder.routes),
                   frames_per_route=len(builder.frames),
                   stage1_steps=int(cfg["stage1_steps"]), stage2_steps=int(cfg["stage2_steps"]),
                   batch_frames=int(cfg["batch_frames"]), leads=list(LEADS),
                   config=cfg, elapsed_s=time.perf_counter() - started,
                   last=history[-1] if history else None)
    (out_dir / "train-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"training done in {summary['elapsed_s']:.1f}s", flush=True)
    return model, summary
