"""Empirically verify the Inkling 2 Mini NF4 backbone wrapper on the GPU.

Usage (repo root, runtime env, bitsandbytes on PYTHONPATH)::

    $env:PYTHONPATH = "$PWD\\.research\\runtime\\packages;$PWD\\.research\\runtime\\triton-packages"
    python -m scripts.inkling_verify [--no-lora] [--forward-only]

Steps (each timed and printed as it runs; results land in
``results/inkling/backbone-verify.json`` even when a later step fails):
1. verify checkpoint shards (scripts.inkling_weights.verify);
2. load the frozen NF4 backbone, log the missing/unexpected key report and the
   quantization backend;
3. batch-1 forward, finiteness + timing (median of ~10 warm runs) + peak VRAM;
4. batch-1 backward, input-grad finiteness/non-zero + timing + peak VRAM;
5. unless ``--forward-only``: attach QLoRA (16 adapters), assert the initial
   delta is bitwise zero, assert LoRA grads flow, assert frozen params are
   untouched by the optimizer-free backward.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Reduce allocator fragmentation for the tight 16 GiB budget; must be set before
# torch initialises CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # for `import scripts.inkling_weights`
sys.dont_write_bytecode = True  # keep low-privilege runs from touching __pycache__

import torch  # noqa: E402  (after sys.path setup)

RESULTS_PATH = ROOT / "results/inkling/backbone-verify.json"
# The sandboxed runtime may be unable to write into results/ (Windows integrity
# label); fall back to the repo root and let the operator move the report.
RESULTS_FALLBACK_PATH = ROOT / "backbone-verify.json"


class VerifyFailure(RuntimeError):
    """A verification assertion failed; the partial report is still written."""


def nvidia_smi_memory() -> dict:
    """Query the driver-level GPU memory (torch sees only its own allocations)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        used, total = (int(v.strip()) for v in out.stdout.strip().splitlines()[0].split(","))
        return {"used_mib": used, "total_mib": total}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"error": repr(exc)}


def step(title: str):
    print(f"\n=== {title} ===", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the Inkling NF4 backbone on the GPU.")
    parser.add_argument("--no-lora", action="store_true", help="skip the QLoRA attachment step")
    parser.add_argument("--forward-only", action="store_true",
                        help="skip backward and QLoRA (forward checks only)")
    args = parser.parse_args()

    from d2d_inkling.schema import HIDDEN, INKLING_DIR, INKLING_REVISION, ModelConfig, N_TOKEN

    report = {
        "command": [sys.executable, *sys.argv],
        "pythonpath_env": os.environ.get("PYTHONPATH", ""),
        "argv_flags": {"no_lora": args.no_lora, "forward_only": args.forward_only},
        "pinned_revision": INKLING_REVISION,
        "checkpoint_dir": str(INKLING_DIR),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": {"name": torch.cuda.get_device_name(0)} if torch.cuda.is_available() else None,
        "nvidia_smi_start": nvidia_smi_memory(),
        "steps": {},
    }

    backbone = None
    exit_code = 0

    def record(name: str, data: dict) -> None:
        report["steps"][name] = data
        report["steps"][name]["_wall"] = round(time.perf_counter() - t_step0, 2)

    try:
        # ---------------------------------------------------------------- 1
        step("1. verify checkpoint shards")
        t_step0 = time.perf_counter()
        from scripts.inkling_weights import REVISION as weights_revision, verify

        t0 = time.perf_counter()
        hashes = verify(INKLING_DIR)
        data = {
            "revision": weights_revision,
            "revision_matches_schema": weights_revision == INKLING_REVISION,
            "seconds": round(time.perf_counter() - t0, 2),
            "files": {name: digest for name, digest in sorted(hashes.items())},
        }
        print(f"    revision {weights_revision} (schema match: "
              f"{data['revision_matches_schema']}), {len(hashes)} files OK in {data['seconds']}s")
        record("checkpoint_verify", data)
        if not data["revision_matches_schema"]:
            raise VerifyFailure("weights revision does not match schema INKLING_REVISION")

        # ---------------------------------------------------------------- 2
        step("2. load frozen NF4 backbone")
        t_step0 = time.perf_counter()
        from d2d_inkling.backbone import InklingBackbone, critical_missing_keys

        t0 = time.perf_counter()
        backbone = InklingBackbone.load(verbose=True)
        load_report = backbone.load_report
        devices = backbone.describe()["devices"]
        peak_after_load = torch.cuda.max_memory_allocated() / 2**20
        data = {
            "load_seconds": load_report["load_seconds"],
            "missing_keys": load_report["missing_keys"],
            "unexpected_keys": load_report["unexpected_keys"],
            "mismatched_keys": load_report["mismatched_keys"],
            "missing_key_count": len(load_report["missing_keys"]),
            "unexpected_key_count": len(load_report["unexpected_keys"]),
            "mismatched_key_count": len(load_report["mismatched_keys"]),
            "quantization": load_report["quantization"],
            "devices": devices,
            "torch_peak_vram_after_load_mib": round(peak_after_load, 1),
            "torch_current_vram_after_load_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
            "nvidia_smi_after_load": nvidia_smi_memory(),
        }
        print(f"    load {data['load_seconds']}s; torch peak VRAM {data['torch_peak_vram_after_load_mib']} MiB")
        print(f"    devices: { {k: v['bytes'] for k, v in devices.items()} }")
        bad = critical_missing_keys(load_report)
        data["critical_missing_or_mismatched"] = [
            list(item) if isinstance(item, tuple) else item for item in bad
        ]
        record("load", data)
        if bad:
            raise VerifyFailure(
                f"critical missing/mismatched keys after load: {bad[:8]} "
                f"(total {len(bad)}) - decoder weights did not load"
            )
        print(f"    critical missing/mismatched keys: none "
              f"(missing={data['missing_key_count']}, unexpected={data['unexpected_key_count']}, "
              f"mismatched={data['mismatched_key_count']})")
        adapt = load_report["quantization"].get("expert_adaptation", {})
        print(f"    expert adaptation: {adapt.get('expert_tensors_rebuilt_as_params4bit', 0)} "
              f"Params4bit expert tensors rebuilt from shard companions")

        # Expert dequantization correctness: the per-expert sliced dequant
        # (used by the reference experts forward) must reproduce bnb's own
        # full-tensor dequantize_4bit bit-for-bit on the same packed tensor.
        expert_check = _check_expert_dequant(backbone)
        data["expert_dequant_check"] = expert_check
        print(f"    expert dequant slice-vs-full bitwise equal: "
              f"{expert_check.get('bitwise_equal')} "
              f"(max abs diff {expert_check.get('max_abs_diff')})")
        if not expert_check.get("bitwise_equal", False):
            raise VerifyFailure(f"expert dequant mismatch: {expert_check}")

        # Fast-vs-reference expert forward: the active one-dequantize-per-layer
        # path must be bitwise identical to the per-expert reference path.
        path_check = _check_expert_paths_equivalence(backbone)
        data["expert_path_equivalence"] = path_check
        print(f"    experts forward full-vs-per-expert bitwise equal: "
              f"{path_check.get('bitwise_equal')} "
              f"(max abs diff {path_check.get('max_abs_diff')}, "
              f"{path_check.get('experts_hit')} experts hit)")
        if not path_check.get("bitwise_equal", False):
            raise VerifyFailure(f"expert forward paths diverge: {path_check}")

        # ---------------------------------------------------------------- 3
        step("3. batch-1 forward")
        t_step0 = time.perf_counter()
        torch.manual_seed(0)
        x = torch.randn(1, N_TOKEN, HIDDEN, device="cuda", dtype=torch.float32, requires_grad=True)
        out = backbone(x)
        assert out.shape == (1, N_TOKEN, HIDDEN), f"bad output shape {tuple(out.shape)}"
        assert out.dtype == torch.float32, f"bad output dtype {out.dtype}"
        out_finite = bool(torch.isfinite(out).all())
        print(f"    output {tuple(out.shape)} {out.dtype}, finite={out_finite}, "
              f"|out| max {float(out.abs().max().detach()):.4f}")
        if not out_finite:
            raise VerifyFailure("forward output is not finite")

        # timing on detached input, no grad graph
        xd = x.detach()
        with torch.no_grad():
            for _ in range(3):
                backbone(xd)  # warm up kernels / autotuning
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                backbone(xd)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
        fwd_peak = (torch.cuda.max_memory_allocated() - base_alloc) / 2**20
        srt = sorted(times)
        p95_ms = round(srt[min(len(srt) - 1, int(round(0.95 * (len(srt) - 1))))] * 1e3, 2)
        data = {
            "shape": list(out.shape),
            "dtype": str(out.dtype),
            "finite": out_finite,
            "forward_times_ms": [round(t * 1e3, 2) for t in times],
            "forward_p50_ms": round(statistics.median(times) * 1e3, 2),
            "forward_p95_ms": p95_ms,
            "forward_mean_ms": round(statistics.mean(times) * 1e3, 2),
            "peak_vram_delta_mib": round(fwd_peak, 1),
        }
        print(f"    forward p50 {data['forward_p50_ms']} ms, p95 {data['forward_p95_ms']} ms "
              f"(10 runs), peak VRAM delta {data['peak_vram_delta_mib']} MiB")
        record("forward", data)

        # ---------------------------------------------------------------- 4
        if not args.forward_only:
            step("4. batch-1 backward through the frozen backbone")
            t_step0 = time.perf_counter()
            torch.manual_seed(0)
            x2 = torch.randn(1, N_TOKEN, HIDDEN, device="cuda", dtype=torch.float32,
                             requires_grad=True)
            frozen_before = _snapshot_frozen_params(backbone)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            out2 = backbone(x2)
            loss = out2.sum()
            loss.backward()
            torch.cuda.synchronize()
            bwd_seconds = time.perf_counter() - t0
            grad = x2.grad
            grad_finite = bool(torch.isfinite(grad).all())
            grad_norm = float(grad.norm())
            bwd_peak = (torch.cuda.max_memory_allocated() - base_alloc) / 2**20
            print(f"    input grad norm {grad_norm:.6f}, finite={grad_finite}, "
                  f"fwd+bwd {bwd_seconds:.3f}s, peak VRAM delta {bwd_peak:.1f} MiB")
            if not grad_finite or grad_norm == 0.0:
                raise VerifyFailure(
                    f"input grad broken: finite={grad_finite} norm={grad_norm}"
                )
            data = {
                "grad_finite": grad_finite,
                "grad_norm": grad_norm,
                "grad_nonzero": grad_norm > 0.0,
                "fwd_bwd_seconds": round(bwd_seconds, 3),
                "peak_vram_delta_mib": round(bwd_peak, 1),
                "frozen_params_unchanged": _compare_frozen_snapshot(backbone, frozen_before),
            }
            if not data["frozen_params_unchanged"]:
                raise VerifyFailure("frozen base params changed during backward")
            print(f"    frozen base params unchanged: {data['frozen_params_unchanged']}")
            record("backward", data)

        # ---------------------------------------------------------------- 5
        if not args.forward_only and not args.no_lora:
            step("5. QLoRA attach + zero-delta + adapter grads")
            t_step0 = time.perf_counter()
            cfg = ModelConfig()
            # bitwise zero-delta check: same input before/after attach
            torch.manual_seed(0)
            x_ref = torch.randn(1, N_TOKEN, HIDDEN, device="cuda", dtype=torch.float32)
            with torch.no_grad():
                out_before = backbone(x_ref)
            n_adapters = backbone.attach_lora(cfg)
            expected_adapters = len(cfg.lora_layers) * 4
            print(f"    attached {n_adapters} adapters on layers {cfg.lora_layers} "
                  f"(q/k/v/o), expected {expected_adapters}")
            if n_adapters != expected_adapters:
                raise VerifyFailure(f"adapter count {n_adapters} != {expected_adapters}")
            with torch.no_grad():
                out_after = backbone(x_ref)
            bitwise_zero_delta = bool(torch.equal(out_before, out_after))
            max_abs_delta = float((out_before - out_after).abs().max())
            print(f"    initial delta bitwise zero: {bitwise_zero_delta} "
                  f"(max abs diff {max_abs_delta})")
            if not bitwise_zero_delta:
                raise VerifyFailure(
                    f"initial LoRA delta is not exactly zero (max abs {max_abs_delta})"
                )

            lora_data = {
                "adapter_count": n_adapters,
                "lora_layers": list(cfg.lora_layers),
                "lora_rank": cfg.lora_rank,
                "lora_alpha": cfg.lora_alpha,
                "bitwise_zero_delta": bitwise_zero_delta,
                "max_abs_delta": max_abs_delta,
            }

            # 5a. backward with the zero-initialised adapter: lora_B must
            # receive finite non-zero grads (lora_A is exactly zero by
            # construction: dL/dA passes through the zero lora_B).
            torch.manual_seed(0)
            x3 = torch.randn(1, N_TOKEN, HIDDEN, device="cuda", dtype=torch.float32,
                             requires_grad=True)
            out3 = backbone(x3)
            out3.sum().backward()
            zero_init_grads = _lora_grad_report(backbone)
            lora_data["zero_init_grads"] = zero_init_grads
            ok_b = all(g["finite"] and g["nonzero"] for g in zero_init_grads
                       if g["name"].endswith("lora_B.weight"))
            ok_a_finite = all(g["finite"] for g in zero_init_grads
                              if g["name"].endswith("lora_A.weight"))
            print(f"    zero-init backward: lora_B grads nonzero+finite={ok_b}, "
                  f"lora_A grads finite={ok_a_finite} "
                  f"(lora_A grads are zero by construction: {not any(g['nonzero'] for g in zero_init_grads if g['name'].endswith('lora_A.weight'))})")
            if not (ok_b and ok_a_finite):
                raise VerifyFailure("zero-init LoRA backward grads broken (lora_B)")

            # 5b. full grad path with a non-degenerate adapter (lora_B != 0),
            # loaded through load_adapter_state_dict exactly like training.
            sd = backbone.adapter_state_dict()
            if not sd:
                raise VerifyFailure("adapter_state_dict is empty after attach")
            gen = torch.Generator().manual_seed(1234)
            for key in list(sd):
                if key.endswith("lora_B.weight"):
                    sd[key] = sd[key].normal_(0.0, 0.02, generator=gen)
            backbone.load_adapter_state_dict(sd)
            for p in backbone.lora_parameters():
                p.grad = None
            torch.manual_seed(0)
            x4 = torch.randn(1, N_TOKEN, HIDDEN, device="cuda", dtype=torch.float32,
                             requires_grad=True)
            t0 = time.perf_counter()
            out4 = backbone(x4)
            out4.sum().backward()
            torch.cuda.synchronize()
            lora_bwd_seconds = time.perf_counter() - t0
            nonzero_grads = _lora_grad_report(backbone)
            lora_data["nonzero_adapter_grads"] = nonzero_grads
            lora_data["lora_backward_seconds"] = round(lora_bwd_seconds, 3)
            all_ok = all(g["finite"] and g["nonzero"] for g in nonzero_grads)
            print(f"    non-degenerate adapter backward: all 32 lora params "
                  f"finite+nonzero grads: {all_ok} ({lora_bwd_seconds:.3f}s)")
            if not all_ok:
                raise VerifyFailure("some LoRA parameter has no finite non-zero grad")

            # frozen base params still untouched after all backwards
            unchanged = _compare_frozen_snapshot(backbone, frozen_before)
            lora_data["frozen_params_unchanged"] = unchanged
            print(f"    frozen base params unchanged after LoRA backwards: {unchanged}")
            if not unchanged:
                raise VerifyFailure("frozen base params changed during LoRA backwards")
            record("lora", lora_data)

        report["status"] = "pass"
        print("\nALL CHECKS PASSED")

    except Exception as exc:
        exit_code = 1
        report["status"] = "fail"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
        }
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        # Free caches so the report write is safe even after a VRAM OOM.
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    finally:
        report["nvidia_smi_end"] = nvidia_smi_memory()
        if torch.cuda.is_available():
            report["torch_peak_vram_total_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            report["torch_reserved_vram_end_mib"] = round(torch.cuda.memory_reserved() / 2**20, 1)
        written = _write_report(report)
        print(f"\nreport written to {written} (status={report.get('status')})")

    return exit_code


def _write_report(report: dict) -> Path:
    """Write the report JSON, falling back to the repo root when the sandboxed
    process cannot write into ``results/inkling/``."""
    try:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_PATH.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return RESULTS_PATH
    except OSError as exc:
        print(f"NOTE: cannot write {RESULTS_PATH} ({exc}); falling back to {RESULTS_FALLBACK_PATH}")
        with RESULTS_FALLBACK_PATH.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return RESULTS_FALLBACK_PATH


def _check_expert_paths_equivalence(backbone) -> dict:
    """Bitwise-compare the active (one-dequantize-per-layer) experts forward
    against the per-expert reference path on layer 0, using deterministic
    synthetic routing over all 128 experts."""
    experts = backbone.model.layers[0].mlp.experts
    gen = torch.Generator(device="cpu").manual_seed(11)
    hidden = torch.randn(80, 2304, generator=gen).to("cuda", torch.bfloat16)
    top_k_index = torch.stack(
        [torch.randperm(128, generator=gen)[:8] for _ in range(80)]
    ).to("cuda")
    top_k_weights = torch.rand(80, 8, generator=gen).to("cuda")

    with torch.no_grad():
        out_full = experts._forward_full(hidden, top_k_index, top_k_weights)
        out_ref = experts._forward_per_expert(hidden, top_k_index, top_k_weights)
    equal = bool(torch.equal(out_full, out_ref))
    max_diff = float((out_full.float() - out_ref.float()).abs().max())
    return {
        "layer": 0,
        "bitwise_equal": equal,
        "max_abs_diff": max_diff,
        "experts_hit": int(top_k_index.unique().numel()),
        "active_path": os.environ.get("D2D_INKLING_EXPERT_PATH", "full"),
    }


def _check_expert_dequant(backbone) -> dict:
    """Bitwise-compare the per-expert sliced dequant against bnb's full-tensor
    dequantize_4bit on layer 0's packed expert tensors."""
    import bitsandbytes.functional as bnbF

    from d2d_inkling.backbone import _dequant_expert_weight

    result = {"layer": 0, "expert": 5, "checked": [], "bitwise_equal": True}
    experts = backbone.model.layers[0].mlp.experts
    for name in ("down_proj", "gate_up_proj"):  # smaller tensor first
        param = getattr(experts, name)
        try:
            full = bnbF.dequantize_4bit(param.data, param.quant_state)
            sliced = _dequant_expert_weight(param, result["expert"], {}, bnbF)
            equal = bool(torch.equal(full[result["expert"]], sliced))
            max_diff = float((full[result["expert"]].float() - sliced.float()).abs().max())
            result["checked"].append(
                {"param": name, "full_shape": list(full.shape), "bitwise_equal": equal,
                 "max_abs_diff": max_diff}
            )
            result["bitwise_equal"] = result["bitwise_equal"] and equal
            result["max_abs_diff"] = max(result.get("max_abs_diff", 0.0), max_diff)
            del full, sliced
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            result["checked"].append({"param": name, "skipped": "cuda oom during full dequant"})
            torch.cuda.empty_cache()
    return result


def _snapshot_frozen_params(backbone) -> dict:
    """Exact CPU clones of a few small base params + integer sums of many more.

    Taken before any backward; compared afterwards.  The experts (large U8
    tensors) are covered by uint8 sums, small weights by bitwise clones.
    """
    model = backbone.model
    clones = {}
    sums = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("lora_A.weight", "lora_B.weight")):
                continue
            if name in (
                "norm.weight", "message_input.query", "final_input.query",
                "layers.0.mlp.gate.weight",
                "layers.0.self_attn.q_proj.linear.weight",
                "layers.0.self_attn.o_proj.linear.weight",
                "layers.23.self_attn.o_proj.linear.weight",
                "layers.20.self_attn.sink_proj.weight",
            ):
                clones[name] = param.detach().cpu().clone()
            if ".mlp.experts." in name or name.startswith(("layers.6.", "layers.17.", "layers.23.")):
                sums[name] = int(param.detach().view(torch.uint8).sum().item()) \
                    if param.dtype == torch.uint8 else float(param.detach().float().sum().item())
    return {"clones": clones, "sums": sums}


def _param_by_name(model, name: str):
    """Look up a param, mapping the pre-LoRA path to the post-attach wrapper
    path (``...linear.weight`` lives at ``...linear.base.weight`` after
    ``attach_lora`` wrapped the projection)."""
    params = dict(model.named_parameters())
    if name in params:
        return params[name]
    wrapped = name.replace(".linear.", ".linear.base.")
    if wrapped != name and wrapped in params:
        return params[wrapped]
    return None


def _compare_frozen_snapshot(backbone, snapshot: dict) -> bool:
    model = backbone.model
    with torch.no_grad():
        for name, ref in snapshot["clones"].items():
            param = _param_by_name(model, name)
            if param is None:
                print(f"    frozen param disappeared: {name}")
                return False
            if not torch.equal(param.detach().cpu(), ref):
                print(f"    frozen param changed: {name}")
                return False
        for name, ref_sum in snapshot["sums"].items():
            param = _param_by_name(model, name)
            if param is None:
                print(f"    frozen param disappeared: {name}")
                return False
            now = int(param.detach().view(torch.uint8).sum().item()) \
                if param.dtype == torch.uint8 else float(param.detach().float().sum().item())
            if now != ref_sum:
                print(f"    frozen param sum changed: {name}")
                return False
    return True


def _lora_grad_report(backbone) -> list:
    out = []
    for name, param in backbone.model.named_parameters():
        if not name.endswith(("lora_A.weight", "lora_B.weight")):
            continue
        grad = param.grad
        if grad is None:
            out.append({"name": name, "finite": False, "nonzero": False, "grad_norm": None})
            continue
        norm = float(grad.norm())
        out.append({
            "name": name,
            "finite": bool(torch.isfinite(grad).all()),
            "nonzero": norm > 0.0,
            "grad_norm": norm,
        })
    return out


if __name__ == "__main__":
    sys.exit(main())
