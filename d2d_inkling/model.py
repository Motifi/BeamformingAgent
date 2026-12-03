"""Integrate tokenizer, frozen Inkling backbone and solver head into a beamforming policy.

The policy maps one whitelisted decision-frame input to one complex beam W[tx, port]
for the next send frame. Everything inside is computed in canonical slot order; the
outer functions apply swap-group representatives and the inverse permutation.
"""
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .schema import (
    EPS,
    K_EVENTS,
    N_TX,
    TX_POWER,
    FrameInput,
    ModelConfig,
    SMALL_BACKBONES,
    canonical_channel,
    inverse_permute_beam,
)


def representative_index(swap_groups: tuple, n: int = N_TX) -> np.ndarray:
    """Canonical slot -> representative canonical slot of its swap group."""
    rep = np.arange(n, dtype=np.int64)
    for group in swap_groups:
        if len(group) < 2:
            continue
        head = int(group[0])
        for slot in group:
            rep[slot] = head
    return rep


def apply_swap_groups(w: torch.Tensor, swap_groups: tuple) -> torch.Tensor:
    """Force every member of a swappable group onto the representative beam."""
    if not any(len(g) >= 2 for g in swap_groups):
        return w
    rep = torch.as_tensor(representative_index(swap_groups), device=w.device)
    return w[:, rep]


def backbone_device(backbone: torch.nn.Module) -> torch.device:
    """Device of the decoder layers (embed_tokens may be CPU-offloaded/meta under device_map)."""
    devices = [param.device for param in backbone.parameters()]
    for device in devices:
        if device.type == "cuda":
            return device
    for device in devices:
        if device.type == "cpu":
            return device
    return torch.device("cpu")


class InklingBeamformer(torch.nn.Module):
    """Numeric tokenizer -> Inkling 2 Mini backbone -> structured solver head."""

    def __init__(self, config: ModelConfig, backbone: torch.nn.Module,
                 tokenizer=None, solver=None):
        super().__init__()
        from .tokenizer import EventTokenizer
        from .solver import SolverHead

        self.config = config
        self.tokenizer = tokenizer if tokenizer is not None else EventTokenizer(config)
        self.solver = solver if solver is not None else SolverHead(config)
        self.backbone = backbone

    # -- batching -----------------------------------------------------------
    def collate(self, frames: Sequence[FrameInput]) -> dict:
        from .tokenizer import collate_frames

        batch = collate_frames(frames)
        if any(frame.swap_groups for frame in frames):
            batch["representatives"] = torch.from_numpy(np.stack(
                [representative_index(frame.swap_groups) for frame in frames]))
        return batch

    # -- forward ------------------------------------------------------------
    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Return (W in canonical slot order complex64 [B, 8, 4], diagnostics)."""
        tokenizer_device = next(self.tokenizer.parameters()).device
        swap_groups = batch.get("swap_groups", ())
        representatives = batch.get("representatives")
        batch = {k: (v.to(tokenizer_device) if torch.is_tensor(v) else v)
                 for k, v in batch.items() if k not in ("swap_groups", "representatives")}
        embeds = self.tokenizer(batch)
        device = backbone_device(self.backbone)
        if device.type != "cpu":
            embeds = embeds.to(device)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = self.backbone(embeds)
        else:
            hidden = self.backbone(embeds)
        hidden = hidden.float()
        # The solver runs outside any low-precision autocast in complex64/FP32.
        w, diagnostics = self.solver(hidden)
        if representatives is None:
            w = apply_swap_groups(w, swap_groups)
        else:
            indices = representatives.to(w.device).unsqueeze(-1).expand_as(w)
            w = w.gather(dim=1, index=indices)
        diagnostics["swap_groups"] = swap_groups
        return w, diagnostics

    def loss(self, batch: dict, h_canonical: torch.Tensor, noise_w: float | torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Negative real-WSR on the true send-frame channel (canonical slot order)."""
        from .wsr import wsr_terms

        w, diagnostics = self.forward(batch)
        weights = batch["weights"].to(w.device)
        rates, wsr = wsr_terms(h_canonical, w, weights, noise_w)
        return -wsr.mean(), {**diagnostics, "rates": rates, "wsr": wsr}

    # -- inference ---------------------------------------------------------
    @torch.no_grad()
    def beam(self, frame: FrameInput) -> tuple[np.ndarray, dict]:
        """Deterministic inference for one frame; returns original-order W [8, 4]."""
        batch = self.collate([frame])
        batch["swap_groups"] = frame.swap_groups
        w, diagnostics = self.forward(batch)
        w = w[0].detach().cpu().numpy()
        return inverse_permute_beam(w, frame.order), diagnostics

    @torch.no_grad()
    def beams(self, frames: Sequence[FrameInput]) -> tuple[list[np.ndarray], dict]:
        """Deterministic inference for a batch of frames; original-order W per frame.

        Batched forward amortizes the backbone's per-forward dequantization cost.
        Each frame retains its own canonical order and swap-group representatives.
        """
        batch = self.collate(frames)
        w, diagnostics = self.forward(batch)
        w = w.detach().cpu().numpy()
        return [inverse_permute_beam(w[i], frame.order) for i, frame in enumerate(frames)], diagnostics

    # -- checkpointing ------------------------------------------------------
    def task_state(self) -> dict:
        return {"tokenizer": self.tokenizer.state_dict(), "solver": self.solver.state_dict()}

    def load_task_state(self, state: dict):
        self.tokenizer.load_state_dict(state["tokenizer"])
        self.solver.load_state_dict(state["solver"])

    def adapter_state(self) -> dict:
        getter = getattr(self.backbone, "adapter_state_dict", None)
        return getter() if getter is not None else {}

    def load_adapter_state(self, state: dict):
        getter = getattr(self.backbone, "load_adapter_state_dict", None)
        if getter is not None:
            getter(state)

    def task_parameters(self):
        return list(self.tokenizer.parameters()) + list(self.solver.parameters())

    def lora_parameters(self):
        getter = getattr(self.backbone, "lora_parameters", None)
        return list(getter()) if getter is not None else []


def save_checkpoint(path: str | Path, model: InklingBeamformer, metadata: dict):
    """Persist base revision, config, task modules, adapters, standardization and seed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        backbone_name=model.backbone.name,
        base_revision=model.backbone.revision,
        model_config=model.config.to_dict(),
        task=model.task_state(),
        adapters=model.adapter_state(),
        metadata=metadata,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path: str | Path, backbone: torch.nn.Module | None = None, *,
                    backbone_name: str | None = None, stub: bool = False) -> tuple[InklingBeamformer, dict]:
    from .backbone import build_backbone
    from .tokenizer import EventTokenizer

    payload = torch.load(path, map_location="cpu", weights_only=True)
    # Legacy Inkling and CPU test checkpoints both stored the pinned Inkling
    # revision. Only an explicit stub request should select the test decoder.
    legacy_stub = "backbone_name" not in payload and (stub or getattr(backbone, "name", None) == "stub")
    saved_name = payload.get("backbone_name", "stub" if legacy_stub else "inkling")
    if stub and saved_name != "stub":
        raise ValueError(f"Expected a stub checkpoint, got {saved_name}")
    if stub and backbone_name == "inkling":
        backbone_name = "stub"
    if backbone_name is not None and saved_name != backbone_name:
        raise ValueError(f"Checkpoint uses {saved_name}, requested {backbone_name}")
    if backbone is None:
        backbone = build_backbone(stub=True) if saved_name == "stub" else build_backbone(name=saved_name)
    if backbone.name != saved_name or (not legacy_stub and backbone.revision != payload["base_revision"]):
        raise ValueError(f"Backbone identity or revision differs from checkpoint {path}")
    config = ModelConfig(**{k: (tuple(v) if k == "lora_layers" else v)
                            for k, v in payload["model_config"].items()})
    if saved_name in SMALL_BACKBONES and config.hidden != backbone.hidden:
        raise ValueError(f"Checkpoint width {config.hidden} differs from {saved_name} width {backbone.hidden}")
    model = InklingBeamformer(config, backbone,
                               tokenizer=EventTokenizer(config), solver=None)
    model.load_task_state(payload["task"])
    if payload["adapters"]:
        attach = getattr(backbone, "attach_lora", None)
        if attach is None:
            raise ValueError(f"Checkpoint contains adapters unsupported by {saved_name}")
        attach(config)
        model.load_adapter_state(payload["adapters"])
    # Preserve Inkling's CPU tokenizer placement. Smaller decoders have room
    # for the task modules on the same device in training and inference.
    model.solver.to(backbone_device(backbone))
    if saved_name in SMALL_BACKBONES:
        model.tokenizer.to(backbone_device(backbone))
    return model, payload["metadata"]


def canonical_label(label, frame: FrameInput) -> tuple[torch.Tensor, float]:
    """Frame label -> canonical-order channel tensor and the noise constant."""
    h = canonical_channel(label, frame.order)
    return torch.from_numpy(np.ascontiguousarray(h)), float(label.noise_w)
