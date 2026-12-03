"""Offline pretrained text decoders for the continuous CSI tokenizer."""
import hashlib
import json

import torch
from torch import nn

from d2d_beamforming.evaluation import file_digest

from .backbone import InklingBackbone, _LoraLinear
from .schema import ROOT, SMALL_BACKBONES, ModelConfig


class SmallBackbone(InklingBackbone):
    """Native Transformers decoder sharing the beamformer's LoRA checkpoint format."""

    def __init__(self, name, revision, model):
        super().__init__()
        self.name = name
        self.revision = revision
        self.model = model.requires_grad_(False).eval()
        self.hidden = model.config.hidden_size
        self.lora_layers = tuple(
            i for i, layer in enumerate(model.layers) if hasattr(layer, "self_attn")
        )[-4:]

    @classmethod
    def load(cls, name):
        from transformers import AutoModel

        spec = SMALL_BACKBONES[name]
        directory = ROOT / ".research" / "pretrained" / name
        config_path = directory / "config.json"
        weights_path = directory / "model.safetensors"
        config_bytes = config_path.read_bytes()
        git_header = f"blob {len(config_bytes)}\0".encode("ascii")
        if hashlib.sha1(git_header + config_bytes).hexdigest() != spec["config_blob"]:
            raise ValueError(f"Configuration differs from the registered revision: {config_path}")
        if json.loads(config_bytes)["model_type"] != spec["model_type"]:
            raise ValueError(f"Unexpected model_type in {config_path}")
        if file_digest(weights_path) != spec["weights_sha256"]:
            raise ValueError(f"Weights differ from the registered revision: {weights_path}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model, loading = AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=dtype, output_loading_info=True,
        )
        for key in ("missing_keys", "mismatched_keys", "error_msgs"):
            if loading.get(key):
                raise ValueError(f"Incomplete decoder load for {name}: {key}={loading[key]}")
        return cls(name, spec["revision"], model.to(device))

    def forward(self, inputs_embeds):
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[-1] != self.hidden:
            raise ValueError(f"Expected [batch, tokens, {self.hidden}], got {tuple(inputs_embeds.shape)}")
        embeds = inputs_embeds.to(self.model.get_input_embeddings().weight)
        return self.model(inputs_embeds=embeds, use_cache=False).last_hidden_state.float()

    def attach_lora(self, config: ModelConfig) -> int:
        """Attach four projections per attention layer, skipping LFM convolution layers."""
        if self._lora_wrappers:
            raise RuntimeError("LoRA adapters are already attached")
        if tuple(config.lora_layers) != self.lora_layers:
            raise ValueError(f"{self.name} expects attention layers {self.lora_layers}")
        output_projection = {"qwen3": "o_proj", "lfm2": "out_proj"}[self.model.config.model_type]
        targets = []
        for index in self.lora_layers:
            attention = self.model.layers[index].self_attn
            for name in ("q_proj", "k_proj", "v_proj", output_projection):
                base = getattr(attention, name)
                if not isinstance(base, nn.Linear):
                    raise TypeError(f"Expected a linear attention projection at layer {index}.{name}")
                targets.append((attention, name, base))
        for attention, name, base in targets:
            adapter = _LoraLinear(base, config.lora_rank, config.lora_alpha)
            setattr(attention, name, adapter)
            self._lora_wrappers.append(adapter)
        return len(self._lora_wrappers)

    def describe(self):
        return dict(name=self.name, revision=self.revision, hidden=self.hidden,
                    model_type=self.model.config.model_type, num_layers=len(self.model.layers),
                    lora_layers=list(self.lora_layers), lora_adapters=len(self._lora_wrappers))
