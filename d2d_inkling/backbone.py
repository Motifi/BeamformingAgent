"""Frozen Inkling 2 Mini NF4 text backbone for the beamforming model.

The wrapper owns the checkpoint's text decoder (``Inkling2LoopTextModel``) loaded
from the pinned prequantized NF4 snapshot (double-quant bitsandbytes 4-bit).  The
beamforming model never uses token ids: the numeric tokenizer produces float32
``inputs_embeds [B, N_TOKEN, HIDDEN]`` which are pushed through the decoder with
``use_cache=False`` under bf16 CUDA autocast; ``last_hidden_state`` comes back in
float32 with live gradients w.r.t. the inputs (the frozen-weights QLoRA premise).

bitsandbytes is imported lazily inside :meth:`InklingBackbone.load` so this module
stays importable on CPU-only setups without the extra runtime package dirs.

Expert loading (routed MoE, 128 experts per layer)
--------------------------------------------------
The pinned snapshot stores each layer's experts as ONE packed NF4 uint8 tensor
per projection (``mlp.experts.gate_up_proj`` / ``down_proj`` plus bnb companion
tensors, flat ``[numel/2, 1]`` storage).  transformers 5.24.0 has no
deserializer for that key layout (its bnb ops only match ``*.weight`` keys), so
a stock load flags the experts as size-mismatched and would reinitialise ~49
GiB of bf16 expert weights.  :meth:`InklingBackbone.load` therefore (1) lets the
expert parameters be created with the checkpoint's flat storage layout so the
packed tensors load 1:1, (2) rebuilds proper ``Params4bit`` tensors from the
companion tensors after loading and (3) swaps each experts module's forward for
an identical-math one that dequantizes on the fly.

Two interchangeable expert forwards are bound per module (selected by
``D2D_INKLING_EXPERT_PATH``, default ``full``):

* ``full`` (default): one bnb ``dequantize_4bit`` per packed tensor per
  layer-execution (the packed storage is expert-major, so slicing the result
  yields per-expert weights); the backward recomputes the same dequantization
  for that layer only - dequantized weights are never retained across layers.
* ``per_expert`` (reference): dequantizes each selected expert's slice
  separately.  ~254 bnb calls per layer-execution make this ~40x slower, but
  it is kept to assert the fast path is bitwise identical.

LoRA notes
----------
``attach_lora`` wraps the inner ``.linear`` projection of ``q_proj``/``k_proj``/
``v_proj``/``o_proj`` on the configured decoder layers (default 20..23, the last
four *independent* post-loop layers; the loop core is 6..17).  A wrapper module
holds the frozen base projection plus ``lora_A``/``lora_B``; ``lora_B`` is
zero-initialised so the wrapped model is bit-identical to the unwrapped one right
after attachment.  Wrapping a *loop* layer is allowed but the same adapter is
then shared across the loop's multiple passes (its update sees several gradient
contributions per forward); the default config never does this.
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .schema import HIDDEN, INKLING_DIR, INKLING_REVISION, SMALL_BACKBONES, ModelConfig

# Default placement: everything on GPU 0 except the (unused) input embedding,
# which stays on CPU RAM because we feed ``inputs_embeds`` directly.
DEFAULT_DEVICE_MAP = {"embed_tokens": "cpu", "": 0}

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_LORA_PARAM_SUFFIXES = ("lora_A.weight", "lora_B.weight")

# bnb companion tensor suffixes stored beside each packed expert tensor.
_EXPERT_SUFFIXES = (
    "absmax",
    "quant_map",
    "nested_absmax",
    "nested_quant_map",
    "quant_state.bitsandbytes__nf4",
)


def _make_flat_experts_init(orig_init):
    """Wrap ``Inkling2LoopExperts.__init__`` so the two expert parameters are
    created with the checkpoint's flat packed-NF4 storage layout
    (``[numel/2, 1]`` uint8) instead of ``[E, 2I, H]`` bf16.

    This makes the prequantized expert tensors load 1:1 through the plain
    key-renaming path (no size mismatch, no ~49 GiB bf16 reinitialisation).
    ``_is_hf_initialized`` keeps transformers' weight init away from the uint8
    tensors.  Only active during :meth:`InklingBackbone.load`; restored after.
    """

    def init(self, config, *args, **kwargs):
        orig_init(self, config, *args, **kwargs)

        def flat(numel: int) -> nn.Parameter:
            # numel is even for this checkpoint; the trailing dim-1 layout
            # matches the safetensors storage exactly.
            p = nn.Parameter(
                torch.empty((numel + 1) // 2, 1, dtype=torch.uint8),
                requires_grad=False,
            )
            p._is_hf_initialized = True  # skip normal_() on uint8 tensors
            return p

        e, h, i = self.num_experts, self.hidden_dim, self.intermediate_dim
        self.gate_up_proj = flat(e * (2 * i) * h)
        self.down_proj = flat(e * h * i)

    return init


def _fix_quantized_experts(model, checkpoint_dir: Path) -> dict:
    """Rebuild :class:`bnb.nn.Params4bit` expert tensors after loading and swap
    each experts module's forward for the dequantize-on-the-fly variant.

    Reads the bnb companion tensors (absmax / quant_map / nested_* /
    quant_state blob) directly from the safetensors shards - stock
    transformers leaves them as "unexpected keys" because no deserializer
    matches the non-``.weight`` expert key names.
    """
    import bitsandbytes as bnb
    from safetensors import safe_open

    index = json.loads(
        (Path(checkpoint_dir) / "model.safetensors.index.json").read_text()
    )["weight_map"]

    fixed = 0
    skipped = []
    for layer_idx, layer in enumerate(model.layers):
        experts = layer.mlp.experts
        for name in ("gate_up_proj", "down_proj"):
            param = getattr(experts, name)
            if not (
                isinstance(param, torch.nn.Parameter)
                and param.dtype == torch.uint8
                and param.dim() == 2
            ):
                skipped.append(f"layers.{layer_idx}.mlp.experts.{name}")
                continue
            prefix = f"model.llm.layers.{layer_idx}.mlp.experts.{name}"
            stats = {}
            with safe_open(str(Path(checkpoint_dir) / index[f"{prefix}.absmax"]),
                           framework="pt", device="cpu") as f:
                for suffix in _EXPERT_SUFFIXES:
                    key = f"{prefix}.{suffix}"
                    if key in index:
                        stats[f"{name}.{suffix}"] = f.get_tensor(key)
            new_param = bnb.nn.Params4bit.from_prequantized(
                data=param.data,
                quantized_stats=stats,
                requires_grad=False,
                device=str(param.device),
            )
            new_param.requires_grad_(False)
            setattr(experts, name, new_param)
            fixed += 1
        # Both expert paths stay callable per module; the active one is the
        # module's forward, the other one is kept as the bitwise reference.
        experts._forward_full = types.MethodType(_experts_forward_full, experts)
        experts._forward_per_expert = types.MethodType(_experts_forward_quantized, experts)
        path = os.environ.get("D2D_INKLING_EXPERT_PATH", "full")
        if path == "per_expert":
            experts.forward = experts._forward_per_expert
        else:
            experts.forward = experts._forward_full

    return {
        "expert_tensors_rebuilt_as_params4bit": fixed,
        "skipped": skipped,
        "experts_forward_path": path,
        "note": (
            "stock transformers 5.24 has no bnb deserializer for the unsloth "
            "expert key layout (flat NF4 U8 under non-.weight names); the "
            "packed tensors load via key renaming and Params4bit are rebuilt "
            "from the shard companions, with a dequantize-on-the-fly forward"
        ),
    }


def _bnb_functional():
    import bitsandbytes.functional as bnbF

    return bnbF


def _experts_eager_math(module, hidden_states, top_k_index, top_k_weights, w_gate_up, w_down):
    """The eager Inkling2Loop experts math (routing loop, softcapped SwiGLU,
    top-k weighting, fp32 index_add accumulation) over already-dequantized
    expert weights ``w_gate_up [E, 2I, H]`` / ``w_down [E, H, I]``.

    Mirrors ``Inkling2LoopExperts.forward`` exactly; differentiable w.r.t.
    ``hidden_states`` when grad is enabled (used for the backward recompute).
    """
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=module.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = int(expert_idx[0])
        if expert_idx == module.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        current_hidden_states = module._apply_gate(F.linear(current_state, w_gate_up[expert_idx]))
        current_hidden_states = F.linear(current_hidden_states, w_down[expert_idx])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
        )
    return final_hidden_states.to(hidden_states.dtype)


def _experts_forward_full(self, hidden_states, top_k_index, top_k_weights):
    """Bound experts forward: one dequantize per packed tensor, recomputed on demand.

    Uses ``torch.utils.checkpoint`` (non-reentrant) instead of a hand-written
    autograd Function: the forward dequantizes the full packed tensors once
    (2 bnb calls per layer-execution) and runs the eager math; during backward
    the checkpoint machinery re-runs that closure, so the ~2 GiB dequantized
    weights live only for the layer currently being differentiated instead of
    being retained across all 24 layers.
    """
    from torch.utils.checkpoint import checkpoint

    def fn(hs):
        bnbF = _bnb_functional()
        w_gate_up = bnbF.dequantize_4bit(self.gate_up_proj.data, self.gate_up_proj.quant_state)
        w_down = bnbF.dequantize_4bit(self.down_proj.data, self.down_proj.quant_state)
        # Mirror the backbone's bf16 autocast (the recompute may run outside the
        # original autocast region): F.linear casts the fp32 activations to the
        # bf16 weight dtype exactly as in the forward.
        with torch.autocast(device_type=hs.device.type, dtype=torch.bfloat16):
            return _experts_eager_math(self, hs, top_k_index, top_k_weights, w_gate_up, w_down)

    return checkpoint(fn, hidden_states, use_reentrant=False)


class _ExpertLinear(torch.autograd.Function):
    """``F.linear(x, dequant(param[expert_idx]))`` with bnb-style memory
    behaviour.

    The dequantized expert weight is never kept for backward: like
    bitsandbytes' own ``MatMul4Bit``, the input gradient re-dequantizes the
    packed ``Params4bit`` slice on the fly, so a grad-enabled forward does not
    accumulate ~2 GiB of expert weights per MoE layer.  The per-forward
    ``absmax_cache`` (one dequantized absmax per packed tensor, ~64 MiB per
    layer) is shared between the forward and backward of that call.
    """

    @staticmethod
    def forward(ctx, x, param, expert_idx, absmax_cache):
        # Stash the packed weight/expert id (constants w.r.t. autograd) on ctx;
        # only ``x`` carries gradients.
        ctx.param = param
        ctx.expert_idx = expert_idx
        ctx.absmax_cache = absmax_cache
        w = _dequant_expert_weight(param, expert_idx, absmax_cache, _bnb_functional())
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        w = _dequant_expert_weight(ctx.param, ctx.expert_idx, ctx.absmax_cache, _bnb_functional())
        grad_x = torch.matmul(grad_output, w.to(grad_output.dtype))
        return grad_x, None, None, None


def _experts_forward_quantized(self, hidden_states, top_k_index, top_k_weights):
    """Reference per-expert path: dequantizes each *selected* expert slice
    separately (~254 bnb calls per layer-execution; ~3 ms dispatch overhead
    each, hence ~40 s per frame).  Kept as the bitwise reference for the
    default one-dequantize-per-layer path (:func:`_experts_forward_full`);
    select it with ``D2D_INKLING_EXPERT_PATH=per_expert``.
    """
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    absmax_cache: dict[int, torch.Tensor] = {}
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        expert_idx = int(expert_idx)
        current_hidden_states = self._apply_gate(
            _ExpertLinear.apply(current_state, self.gate_up_proj, expert_idx, absmax_cache)
        )
        current_hidden_states = _ExpertLinear.apply(
            current_hidden_states, self.down_proj, expert_idx, absmax_cache
        )
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
        )
    return final_hidden_states.to(hidden_states.dtype)


def _dequant_expert_weight(
    param,
    expert_idx: int,
    absmax_cache: dict,
    bnbF,
) -> torch.Tensor:
    """Dequantize one expert's slice of a packed 3-D NF4 ``Params4bit``.

    The packed storage is expert-major flat ``[numel/2, 1]``; expert ``i``
    occupies rows ``[i*rows, (i+1)*rows)`` with a contiguous, aligned slice of
    the (double-quantized) absmax scales.  Mirrors bnb's own nested-absmax
    handling in ``dequantize_4bit``.
    """
    qs = param.quant_state
    num_experts, out_f, in_f = (int(s) for s in qs.shape)
    rows = param.shape[0] // num_experts
    if rows * 2 != out_f * in_f or (out_f * in_f) % qs.blocksize != 0:
        raise ValueError(
            f"unexpected packed expert layout: storage {tuple(param.shape)} "
            f"vs quant_state shape {tuple(qs.shape)} blocksize {qs.blocksize}"
        )
    A = param.data[expert_idx * rows : (expert_idx + 1) * rows]

    cached = absmax_cache.get(id(param))
    if cached is None:
        if qs.nested:
            # identical to bitsandbytes' own nested branch of dequantize_4bit
            cached = bnbF.dequantize_blockwise(qs.absmax, qs.state2) + qs.offset
            if cached.dtype != torch.float32:
                cached = cached.float()
        else:
            cached = qs.absmax.float()
        absmax_cache[id(param)] = cached
    blocks = (out_f * in_f) // qs.blocksize
    absmax = cached[expert_idx * blocks : (expert_idx + 1) * blocks]

    state = bnbF.QuantState(
        absmax=absmax,
        shape=torch.Size((out_f, in_f)),
        code=qs.code,
        blocksize=qs.blocksize,
        quant_type=qs.quant_type,
        dtype=qs.dtype,
    )
    return bnbF.dequantize_4bit(A, state)


class _LoraLinear(nn.Module):
    """Thin LoRA wrapper around a frozen projection linear (bnb ``Linear4bit``).

    ``forward(x) = base(x) + scaling * lora_B(lora_A(x))`` with
    ``scaling = alpha / rank``.  ``lora_B`` is zero-initialised, so the initial
    adapter delta is exactly zero.  Only the base module must stay frozen; the
    two LoRA linears are the trainable parameters.  The parents only call the
    wrapped module (``parent.linear(x)``), so preserving the full attribute
    surface of the base is unnecessary - but ``in_features``/``out_features`` are
    mirrored for convenience.
    """

    def __init__(self, base: nn.Module, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.in_features = base.in_features
        self.out_features = base.out_features
        # Match the base module's compute dtype AND device (bf16 + cuda for the
        # NF4 backbone): a fresh nn.Linear starts on CPU, so cast and place it.
        dtype = getattr(base, "compute_dtype", None)
        if dtype is None:
            dtype = next(p for p in base.parameters(recurse=False)).dtype
        device = next(base.parameters()).device
        self.lora_A = nn.Linear(self.in_features, self.rank, bias=False).to(device=device, dtype=dtype)
        self.lora_B = nn.Linear(self.rank, self.out_features, bias=False).to(device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.lora_parameters():
            p.requires_grad_(True)

    def lora_parameters(self) -> list:
        return [self.lora_A.weight, self.lora_B.weight]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Cast the input to the adapter dtype (the base compute dtype); inside
        # the backbone's autocast region this is a no-op for bf16 activations.
        delta = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype)))
        return out + self.scaling * delta


class InklingBackbone(nn.Module):
    """Frozen Inkling 2 Mini NF4 text backbone; numeric path via
    ``inputs_embeds`` with ``use_cache=False``."""

    name = "inkling"
    revision = INKLING_REVISION

    def __init__(self):
        super().__init__()
        self.model = None  # the loaded Inkling2LoopTextModel (set by load())
        self.load_report: dict[str, Any] = {}
        self._lora_wrappers: list[_LoraLinear] = []

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls, device_map: dict | None = None, verbose: bool = False
    ) -> "InklingBackbone":
        """Load and freeze the NF4 text decoder.

        ``device_map`` defaults to :data:`DEFAULT_DEVICE_MAP` (embeddings on CPU,
        decoder on GPU 0).  Returns the backbone with ``load_report`` populated
        (wall time, missing/unexpected/mismatched keys, quantization backend).
        ``verbose`` prints the report as it is built.

        Loading notes (all verified empirically against transformers 5.24.0):

        * The pinned snapshot is the multimodal Inkling2Loop checkpoint; we pass
          its ``text_config`` explicitly.  The text config does not carry
          ``quantization_config`` (it lives on the composite config), so we copy
          the checkpoint's quantization dict onto the text config - this makes
          the bnb quantizer run in *pre-quantized* mode, which deserializes the
          NF4 companion tensors (``weight.absmax`` / ``quant_map`` /
          ``quant_state.bitsandbytes__nf4`` ...) of every ``Linear4bit``.
        * A bnb-quantized checkpoint only tolerates cpu/disk entries in
          ``device_map`` when ``llm_int8_enable_fp32_cpu_offload`` is enabled
          (checked by ``Bnb4BitHfQuantizer.validate_environment``).  The flag is
          set inside the config-side quantization dict (passing a modified
          ``quantization_config`` to ``from_pretrained`` would NOT overwrite it:
          ``BitsAndBytesConfig`` is not a "loading attributes" config type).
        * The routed experts are stored as one flat NF4 uint8 tensor per layer
          (``mlp.experts.gate_up_proj`` / ``down_proj`` + bnb companions) - a
          format stock transformers has no deserializer for (its bnb ops only
          match ``*.weight``-suffixed keys).  We therefore let the expert
          parameters be created with the checkpoint's flat storage layout (see
          :func:`_make_flat_experts_init`), let the packed tensors load 1:1, and
          afterwards rebuild proper ``Params4bit`` tensors from the companion
          tensors and patch the experts forward to dequantize per expert on the
          fly (:func:`_fix_quantized_experts`).
        """
        self = cls()
        dm = dict(DEFAULT_DEVICE_MAP) if device_map is None else dict(device_map)

        # Lazy, heavy imports (torch already imported): transformers and
        # bitsandbytes are only needed to actually load weights.
        from transformers import Inkling2LoopConfig
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopExperts,
            Inkling2LoopTextModel,
        )

        cfg = Inkling2LoopConfig.from_pretrained(str(INKLING_DIR))
        text_cfg = cfg.text_config

        # Pre-quantized bnb mode + optional fp32-cpu-offload flag.
        qcfg = copy.deepcopy(getattr(cfg, "quantization_config", None))
        if isinstance(qcfg, dict):
            if any(str(v) in ("cpu", "disk") for v in dm.values()):
                qcfg["llm_int8_enable_fp32_cpu_offload"] = True
            text_cfg.quantization_config = qcfg

        # Flat-uint8 expert skeleton (matches the checkpoint's packed storage
        # exactly) so the expert tensors load without a shape mismatch.
        experts_cls = Inkling2LoopExperts
        orig_init = experts_cls.__init__
        experts_cls.__init__ = _make_flat_experts_init(orig_init)
        t0 = time.perf_counter()
        try:
            model, loading_info = Inkling2LoopTextModel.from_pretrained(
                str(INKLING_DIR),
                config=text_cfg,
                dtype=torch.bfloat16,
                device_map=dm,
                output_loading_info=True,
            )
        finally:
            experts_cls.__init__ = orig_init
        load_seconds = time.perf_counter() - t0

        expert_report = _fix_quantized_experts(model, INKLING_DIR)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model

        report = _build_load_report(model, loading_info, load_seconds)
        report["quantization"]["expert_adaptation"] = expert_report
        self.load_report = report
        if verbose:
            _print_report(report)
        return self

    # --------------------------------------------------------------- forward
    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """``[B, N_TOKEN, HIDDEN]`` float32 (grad-enabled allowed) ->
        ``last_hidden_state [B, N_TOKEN, HIDDEN]`` float32.

        The decoder call runs under bf16 CUDA autocast with ``use_cache=False``
        and no attention mask (pure causal, no padding).  Gradient mode is left
        to the caller: with grad enabled, the input keeps its grad path through
        the frozen backbone.
        """
        if self.model is None:
            raise RuntimeError("InklingBackbone is not loaded; call .load() first")
        if inputs_embeds.dim() != 3 or inputs_embeds.shape[-1] != HIDDEN:
            raise ValueError(
                f"expected inputs_embeds [B, T, {HIDDEN}], got {tuple(inputs_embeds.shape)}"
            )
        # Keep the input's autograd graph intact when moving devices.  Note:
        # with the default device_map accelerate keeps the unused embed_tokens
        # module on the meta device (its weights live in the offload state
        # dict), so the target device is taken from the decoder layers.
        if inputs_embeds.device.type != "cuda":
            target = next(
                p.device for p in self.model.layers[0].parameters() if p.device.type != "meta"
            )
            inputs_embeds = inputs_embeds.to(target)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(input_ids=None, inputs_embeds=inputs_embeds, use_cache=False)
        return out.last_hidden_state.float()

    # ------------------------------------------------------------------ lora
    def attach_lora(self, config: ModelConfig) -> int:
        """Wrap q/k/v/o inner ``.linear`` of the configured decoder layers with
        rank-``config.lora_rank`` LoRA (alpha ``config.lora_alpha``,
        ``scaling = alpha / rank``, zero-init B -> exact zero initial delta).

        Returns the number of adapters (layers x 4 projections).  Attaching to
        a loop layer (6..17 for this checkpoint) is permitted but the adapter is
        shared across the loop's passes; the default ``lora_layers`` never does.
        """
        if self.model is None:
            raise RuntimeError("InklingBackbone is not loaded; call .load() first")
        if self._lora_wrappers:
            raise RuntimeError("LoRA adapters are already attached")

        loop_start = self.model.config.loop_layer_index_start
        loop_end = self.model.config.loop_layer_index_end
        layers = self.model.layers
        count = 0
        for idx in config.lora_layers:
            if not 0 <= idx < len(layers):
                raise ValueError(f"layer index {idx} out of range")
            attn = layers[idx].self_attn
            for proj in _PROJECTIONS:
                parent = getattr(attn, proj)
                base = parent.linear
                wrapper = _LoraLinear(base, config.lora_rank, config.lora_alpha)
                parent.linear = wrapper
                self._lora_wrappers.append(wrapper)
                count += 1
        return count

    def _adapter_param_items(self):
        if self.model is None:
            return
        for name, param in self.model.named_parameters():
            if name.endswith(_LORA_PARAM_SUFFIXES):
                yield name, param

    def adapter_state_dict(self) -> dict:
        """LoRA parameters only (empty before ``attach_lora``), CPU copies."""
        return {
            name: param.detach().cpu().clone()
            for name, param in self._adapter_param_items()
        }

    def load_adapter_state_dict(self, sd: dict) -> None:
        """Load a state dict produced by :meth:`adapter_state_dict` (strict)."""
        if self.model is None:
            raise RuntimeError("InklingBackbone is not loaded; call .load() first")
        params = dict(self._adapter_param_items())
        missing = [k for k in params if k not in sd]
        unexpected = [k for k in sd if k not in params]
        if missing or unexpected:
            raise KeyError(
                f"adapter state dict mismatch: missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        with torch.no_grad():
            for key, value in sd.items():
                param = params[key]
                param.copy_(value.to(device=param.device, dtype=param.dtype))

    def lora_parameters(self) -> list:
        """Trainable LoRA parameters for the optimizer (empty before attach)."""
        return [p for _, p in self._adapter_param_items()]

    # -------------------------------------------------------------- describe
    def describe(self) -> dict:
        """Human/JSON summary: revision, bnb version, quantized tensors,
        dtype and per-device placement."""
        if self.model is None:
            return {"loaded": False, "revision": INKLING_REVISION}
        model = self.model
        config = model.config
        devices: dict[str, dict[str, int]] = {}
        for name, param in model.named_parameters():
            dev = str(param.device)
            slot = devices.setdefault(dev, {"params": 0, "bytes": 0})
            slot["params"] += 1
            slot["bytes"] += param.numel() * param.element_size()
        quant = dict(self.load_report.get("quantization", {}))
        quant["lora_adapters"] = len(self._lora_wrappers)
        return {
            "loaded": True,
            "revision": INKLING_REVISION,
            "checkpoint_dir": str(INKLING_DIR),
            "hidden": config.hidden_size,
            "num_layers": len(model.layers),
            "loop_layers": [config.loop_layer_index_start, config.loop_layer_index_end],
            "loop_num_passes": config.loop_num_passes,
            "compute_dtype": "bfloat16",
            "quantization": quant,
            "devices": devices,
        }


class _StubBlock(nn.Module):
    """One causal self-attention + MLP block of :class:`BackboneStub`."""

    def __init__(self, hidden: int, gen: torch.Generator):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
        )
        for m in (self.query, self.key, self.value, self.out):
            nn.init.normal_(m.weight, mean=0.0, std=0.02, generator=gen)
            nn.init.zeros_(m.bias)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02, generator=gen)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        logits = q @ k.transpose(-1, -2) / math.sqrt(h)
        # Causal mask BEFORE softmax, so future keys/values cannot even reach
        # the normalizer: token i is exactly independent of tokens j > i.
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=logits.device))
        att = torch.softmax(logits.masked_fill(~causal, float("-inf")), dim=-1)
        x = x + self.out(att @ v)
        return x + self.mlp(x)


class BackboneStub(nn.Module):
    """Deterministic CPU stub of the backbone for unit tests.

    A two-layer causal self-attention + MLP transformer with hidden ``hidden``
    (default 2304): ``[B, T, hidden] -> [B, T, hidden]``, strictly causal, seed
    fixed at construction, no dropout.  Only used where the NF4 backbone cannot
    run (CPU-only test environments).
    """

    name = "stub"
    revision = "deterministic-stub-v1"

    def __init__(self, hidden: int = 2304, seed: int = 0):
        super().__init__()
        self.hidden = hidden
        gen = torch.Generator().manual_seed(seed)
        self.blocks = nn.ModuleList([_StubBlock(hidden, gen), _StubBlock(hidden, gen)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        x = inputs_embeds
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def build_backbone(stub: bool = False, name: str = "inkling") -> nn.Module:
    if stub:
        if name != "inkling":
            raise ValueError(f"--stub cannot be combined with pretrained backbone {name}")
        return BackboneStub()
    if name == "inkling":
        return InklingBackbone.load()
    if name not in SMALL_BACKBONES:
        raise ValueError(f"Unknown pretrained backbone {name!r}")
    from .small_backbone import SmallBackbone

    return SmallBackbone.load(name)


# ------------------------------------------------------------------ reporting
def _build_load_report(model, loading_info: dict, load_seconds: float) -> dict:
    """Summarise the from_pretrained load report and quantization backend."""
    missing = sorted(loading_info.get("missing_keys", []) or [])
    unexpected = sorted(loading_info.get("unexpected_keys", []) or [])
    mismatched = loading_info.get("mismatched_keys", []) or []
    mismatched = sorted(
        [m if isinstance(m, str) else list(map(str, m)) for m in mismatched]
    )

    report: dict[str, Any] = {
        "load_seconds": round(load_seconds, 2),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "mismatched_keys": mismatched,
    }

    # Quantization backend: count bitsandbytes Params4bit tensors and the bnb
    # Linear4bit modules; record a few sample quant_state markers.
    import bitsandbytes as bnb

    params4bit = 0
    expert_params4bit = 0
    samples = []
    for name, param in model.named_parameters():
        if isinstance(param, bnb.nn.Params4bit):
            params4bit += 1
            if ".mlp.experts." in name:
                expert_params4bit += 1
            if len(samples) < 5:
                qs = getattr(param, "quant_state", None)
                samples.append(
                    {
                        "name": name,
                        "storage_shape": list(param.shape),
                        "quant_type": getattr(param, "quant_type", None),
                        "quant_state_dtype": str(getattr(qs, "dtype", None)),
                        "quant_state_shape": list(getattr(qs, "shape", None) or []),
                        "nested_double_quant": bool(getattr(qs, "nested", False)),
                        "blocksize": getattr(qs, "blocksize", None),
                    }
                )
    linear4bit = sum(
        1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)
    )
    report["quantization"] = {
        "bitsandbytes_version": bnb.__version__,
        "params4bit_count": params4bit,
        "expert_params4bit_count": expert_params4bit,
        "linear4bit_module_count": linear4bit,
        "sample_quantized_params": samples,
    }
    return report


def _print_report(report: dict) -> None:
    print(f"[backbone] load time {report['load_seconds']}s")
    print(f"[backbone] missing keys ({len(report['missing_keys'])}):")
    for k in report["missing_keys"][:20]:
        print(f"    MISSING {k}")
    print(f"[backbone] unexpected keys ({len(report['unexpected_keys'])}):")
    for k in report["unexpected_keys"][:20]:
        print(f"    unexpected {k}")
    print(f"[backbone] mismatched keys ({len(report['mismatched_keys'])}):")
    for k in report["mismatched_keys"][:20]:
        print(f"    MISMATCHED {k}")
    q = report["quantization"]
    print(
        f"[backbone] bnb {q['bitsandbytes_version']}: {q['params4bit_count']} Params4bit "
        f"({q['expert_params4bit_count']} expert tensors), {q['linear4bit_module_count']} Linear4bit modules"
    )
    for s in q["sample_quantized_params"]:
        print(f"[backbone]   {s['name']}: {s['quant_type']} storage={s['storage_shape']}")


def critical_missing_keys(report: dict) -> list:
    """Missing/mismatched keys that break the decoder (must be empty).

    Everything under ``layers.*`` (attention, MoE experts, message gates,
    convolutions), plus the model-level norms/residual blocks and embeddings.
    Anything else (e.g. a surplus checkpoint query whose target index does not
    exist) is tolerated.
    """
    bad = []
    for key in report.get("missing_keys", []):
        if key.startswith(("layers.", "norm.", "final_input.", "message_input.", "embed_tokens.")):
            bad.append(("missing", key))
    for m in report.get("mismatched_keys", []):
        key = m[0] if isinstance(m, (list, tuple)) else str(m)
        if key.startswith(("layers.", "norm.", "final_input.", "message_input.", "embed_tokens.")):
            bad.append(("mismatched", m if isinstance(m, (list, tuple)) else key))
    return bad

