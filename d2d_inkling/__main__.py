"""Train, score and verify the Inkling beamforming model."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .schema import ROOT, SMALL_BACKBONES, ModelConfig, TrainConfig


def _cmd_verify(args):
    script = ROOT / "scripts/inkling_verify.py"
    command = [sys.executable, str(script)]
    if args.forward_only:
        command.append("--forward-only")
    if args.no_lora:
        command.append("--no-lora")
    env = dict(os.environ)
    packages = ROOT / ".research/runtime/packages"
    triton = ROOT / ".research/runtime/triton-packages"
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(packages), str(triton)) if p)
    raise SystemExit(subprocess.call(command, env=env, cwd=str(ROOT)))


def _cmd_train(args):
    from .train import train

    scale = args.role_init_scale
    if scale is None and args.backbone == "lfm2-230m":
        scale = 0.02
    model_config = ModelConfig(k_events=args.history_k, price_mode=args.price_mode,
                               role_init_scale=scale)
    cfg = TrainConfig(seed=args.seed, optimizer=args.optimizer)
    if args.train_maps is not None:
        cfg.maps_train = args.train_maps
    if args.eval_steps is not None:
        cfg.eval_steps = args.eval_steps
    if args.steps:
        cfg.stage1_steps = args.steps
        cfg.stage2_steps = max(4, args.steps // 3)
    if args.batch:
        cfg.batch_frames = args.batch
    quick = args.quick
    if quick:
        cfg.quick_check_steps = args.steps or cfg.quick_check_steps
    if args.no_lora:
        cfg.stage2_steps = 0
    out_dir = args.out or Path("results") / args.backbone / "runs" / "main"
    train(cfg, model_config, out_dir, stub=args.stub, quick=quick, backbone_name=args.backbone)


def _cmd_score(args):
    from .score import score

    summary = score(args.checkpoint, args.panel, args.out, stub=args.stub,
                    release_holdout=args.release_holdout, max_routes=args.max_routes,
                    batch_size=args.batch_size, latency_frames=args.latency_frames, backbone_name=args.backbone)
    panel = args.panel
    print(f"{summary['backbone']} {panel} ({summary['panel_scope']})  {summary['mean_wsr_bit_s_hz']:.6f} bit/s/Hz  "
          f"({summary['maps']} maps, {summary['frames']:,} frames, ideal delivery)")
    latency = summary["latency_ms"]
    if latency["measured_frames"]:
        print(f"  batch=1 latency ms  p50 {latency['p50']:.2f}  p95 {latency['p95']:.2f}  "
              f"p99 {latency['p99']:.2f}  (budget {latency['frame_budget_ms']:.0f}, "
              f"on-time {latency['on_time_rate'] * 100:.1f}% of {latency['measured_frames']} "
              f"timed frames, {latency['scope']})")
    if args.write_summary:
        records = Path(summary["records"])
        target = records.with_name(records.stem.replace("beam-records-", "score-", 1) + ".json")
        target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  summary written to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    verify = commands.add_parser("verify", help="Load the real NF4 backbone and verify forward/backward on GPU")
    verify.add_argument("--forward-only", action="store_true", help="Skip the QLoRA backward checks")
    verify.add_argument("--no-lora", action="store_true", help="Skip the QLoRA adapter checks")
    verify.set_defaults(func=_cmd_verify)

    train_cmd = commands.add_parser("train", help="Train task modules, then tune backbone adapters")
    train_cmd.add_argument("--backbone", choices=("inkling", *SMALL_BACKBONES), default="inkling")
    train_cmd.add_argument("--out", help="Output directory (default: results/<backbone>/runs/main)")
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--steps", type=int, default=0, help="Override stage-1 steps")
    train_cmd.add_argument("--batch", type=int, default=0, help="Override frames per step")
    train_cmd.add_argument("--train-maps", type=int, help="Number of registered maps in the fixed nested training subset")
    train_cmd.add_argument("--eval-steps", type=int, help="Evaluate and save a checkpoint at this step interval in each stage")
    train_cmd.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    train_cmd.add_argument("--role-init-scale", type=float,
                           help="Initial role-table multiplier (LFM2.5 230M: 0.02; other models: 1). "
                                "Use 1 to reproduce original LFM runs.")
    train_cmd.add_argument("--history-k", type=int, default=4, choices=(1, 4, 8))
    train_cmd.add_argument("--price-mode", default="learned", choices=("learned", "fixed", "identity"))
    train_cmd.add_argument("--quick", action="store_true", help="Small-scale training check")
    train_cmd.add_argument("--stub", action="store_true", help="Use the CPU backbone stub (smoke tests)")
    train_cmd.add_argument("--no-lora", action="store_true", help="Skip the adapter tuning stage")
    train_cmd.set_defaults(func=_cmd_train)

    score_cmd = commands.add_parser("score", help="Score a checkpoint on the dev or holdout panel")
    score_cmd.add_argument("--checkpoint", required=True)
    score_cmd.add_argument("--panel", default="dev", choices=("dev", "holdout"))
    score_cmd.add_argument("--backbone", choices=("inkling", *SMALL_BACKBONES),
                           help="Require the checkpoint to match this backbone (default: infer from checkpoint)")
    score_cmd.add_argument("--out", help="Output directory (default: results/<backbone>/score)")
    score_cmd.add_argument("--stub", action="store_true")
    score_cmd.add_argument("--max-routes", type=int, default=0,
                           help="Score only the first N routes (indicative subset; 0 = all)")
    score_cmd.add_argument("--batch-size", type=int, default=1,
                           help="Frames per forward for the WSR computation (amortizes the "
                                "frozen backbone's per-forward dequantization cost)")
    score_cmd.add_argument("--latency-frames", type=int, default=0,
                           help="Optionally time the first N frames at batch size 1 (default: 0). "
                                "WSR always assumes ideal delivery for every frame.")
    score_cmd.add_argument("--release-holdout", action="store_true",
                           help="Required to touch the 12 reserved holdout maps")
    score_cmd.add_argument("--write-summary", action="store_true")
    score_cmd.set_defaults(func=_cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
