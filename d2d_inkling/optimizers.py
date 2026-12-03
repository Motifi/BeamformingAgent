"""Optimizers for the numeric tokenizer, physical readout and optional LoRA stage."""
import torch
from torch import nn


# These projections transform latent task features. All raw-input projections,
# interfaces to the pretrained decoder, and physical output heads retain AdamW.
_MUON_HIDDEN_LAYERS = (
    "tokenizer.event_mlp.2",
    "tokenizer.link_mlp.0",
    "solver.trunk.2",
)


class BeamformerOptimizer:
    """Present the active parameter groups together for global gradient clipping."""

    def __init__(self, name, optimizers):
        self.name = name
        self._optimizers = optimizers
        self.param_groups = [group for opt in optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none=True):
        for opt in self._optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self._optimizers:
            opt.step()

    def describe(self):
        groups = []
        for opt in self._optimizers:
            for group in opt.param_groups:
                info = dict(group=group["group_name"], optimizer=type(opt).__name__,
                            lr=group["lr"], weight_decay=group["weight_decay"],
                            parameters=sum(p.numel() for p in group["params"]),
                            parameter_names=list(group["param_names"]))
                if group["group_name"] == "task_hidden":
                    info.update(adjust_lr_fn=group["adjust_lr_fn"], momentum=group["momentum"],
                                nesterov=group["nesterov"], ns_steps=group["ns_steps"])
                groups.append(info)
        return dict(name=self.name, groups=groups)


def build_optimizer(model, cfg, use_adapters: bool):
    """Build fresh optimizer state for exactly the parameters in the selected stage."""
    if cfg.optimizer not in ("adamw", "muon"):
        raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")
    task = [p for p in model.task_parameters() if p.requires_grad]
    adapters = [p for p in model.lora_parameters() if p.requires_grad] if use_adapters else []
    names = {id(p): name for name, p in model.named_parameters()}
    selected = {id(p) for p in task + adapters}
    if len(selected) != len(task) + len(adapters) or not selected.issubset(names):
        raise ValueError("Stage parameters must be unique and registered on the beamformer")

    def group(label, params, lr):
        return dict(group_name=label, params=params, param_names=[names[id(p)] for p in params], lr=lr)

    optimizers = []
    if cfg.optimizer == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("The Muon comparison requires torch.optim.Muon (project pins PyTorch 2.9.1)")
        hidden_ids = set()
        for path in _MUON_HIDDEN_LAYERS:
            layer = model.get_submodule(path)
            if not isinstance(layer, nn.Linear) or layer.weight.ndim != 2:
                raise ValueError(f"Expected a hidden task Linear weight at {path}")
            hidden_ids.add(id(layer.weight))
        hidden = [p for p in task if id(p) in hidden_ids]
        if not hidden:
            raise ValueError("Muon requires a trainable hidden task matrix")
        optimizers.append(torch.optim.Muon(
            [group("task_hidden", hidden, cfg.task_lr)], lr=cfg.task_lr,
            weight_decay=cfg.weight_decay, adjust_lr_fn="match_rms_adamw"))
        task = [p for p in task if id(p) not in hidden_ids]

    adam_groups = []
    if task:
        adam_groups.append(group("task", task, cfg.task_lr))
    if adapters:
        adam_groups.append(group("lora", adapters, cfg.lora_lr))
    if adam_groups:
        optimizers.append(torch.optim.AdamW(adam_groups, lr=cfg.task_lr, weight_decay=cfg.weight_decay))
    if not optimizers:
        raise ValueError("The stage has no trainable beamformer parameters")
    return BeamformerOptimizer(cfg.optimizer, optimizers)
