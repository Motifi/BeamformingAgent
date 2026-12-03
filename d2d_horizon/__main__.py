"""Command-line entries for the CSI-age / solver-comparison round.

Run from the repository root with ``.research/rt-env/Scripts/python.exe -m d2d_horizon``.

Commands
--------
``clock``   Re-run the archived analytic scheduling-horizon diagnostic.
``train``   Train one locked Inkling configuration (``perfect`` or ``aged``).
``score``   Score one locked checkpoint on the shared 512-frame panel.
``aging``   Score the pure-aging curve from a locked group-1 checkpoint.
``latency`` Measure batch=1 inference latency (reported separately from WSR).
``verify``  Causality and contract checks for the Inkling front end.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .panel import ROOT


def _env():
    environment = dict(os.environ)
    packages = ROOT / ".research/runtime/packages"
    triton = ROOT / ".research/runtime/triton-packages"
    parts = [str(ROOT), str(packages), str(triton)]
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join([p for p in parts + ([existing] if existing else []) if p])
    environment.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    return environment


def _cmd_clock(args):
    command = [sys.executable, "-m", "results.inkling.diagnostics.analyze_scheduling_horizon"]
    raise SystemExit(subprocess.call(command, env=_env(), cwd=str(ROOT)))


def _cmd_train(args):
    from d2d_inkling.schema import ModelConfig

    from .train import train

    cfg = dict(seed=args.seed, batch_frames=args.batch, stage1_steps=args.stage1,
               stage2_steps=args.stage2, task_lr=args.task_lr, lora_lr=args.lora_lr,
               weight_decay=0.0, grad_clip=1.0, log_every=args.log_every,
               save_every=args.save_every, standardizer_frames=args.standardizer_frames,
               maps=args.maps)
    model_config = ModelConfig(k_events=4)
    train(args.task, args.out, cfg, model_config, stub=args.stub, resume=args.resume)


def _cmd_score(args):
    from .score import score_group1, score_group2

    if args.group == "group1":
        score_group1(args.checkpoint, args.out, batch_size=args.batch_size,
                     latency_frames=args.latency_frames, stub=args.stub)
    else:
        score_group2(args.checkpoint, args.out, batch_size=args.batch_size,
                     latency_frames=args.latency_frames, stub=args.stub,
                     leads=tuple(int(x) for x in args.leads.split(",")) if args.leads else None)


def _cmd_aging(args):
    from .score import score_aging

    score_aging(args.checkpoint, args.out, batch_size=args.batch_size, stub=args.stub,
                age_aware=args.age_aware)


def _cmd_latency(args):
    from .score import measure_latency

    measure_latency(args.checkpoint, args.out, args.group, frames=args.frames, stub=args.stub)


def _cmd_verify(args):
    from .verify import verify_inkling_inputs

    verify_inkling_inputs(args.checkpoint, args.out, stub=args.stub)


def _bootstrap_runtime_paths():
    """Make the pinned bitsandbytes / triton runtime dirs importable for the backbone."""
    for extra in (ROOT, ROOT / ".research/runtime/packages", ROOT / ".research/runtime/triton-packages"):
        text = str(extra)
        if Path(text).is_dir() and text not in sys.path:
            sys.path.insert(0, text)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def main(argv=None):
    _bootstrap_runtime_paths()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    clock = commands.add_parser("clock", help="Re-run the analytic scheduling-horizon diagnostic")
    clock.set_defaults(func=_cmd_clock)

    train_cmd = commands.add_parser("train", help="Train one locked Inkling configuration")
    train_cmd.add_argument("--task", required=True, choices=("perfect", "aged"))
    train_cmd.add_argument("--out", required=True)
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--batch", type=int, default=8)
    train_cmd.add_argument("--stage1", type=int, default=160)
    train_cmd.add_argument("--stage2", type=int, default=0)
    train_cmd.add_argument("--task-lr", type=float, default=3e-4)
    train_cmd.add_argument("--lora-lr", type=float, default=1e-4)
    train_cmd.add_argument("--log-every", type=int, default=5)
    train_cmd.add_argument("--save-every", type=int, default=20)
    train_cmd.add_argument("--standardizer-frames", type=int, default=1200)
    train_cmd.add_argument("--maps", type=int, default=0, help="0 = all 160 training maps")
    train_cmd.add_argument("--resume", default=None)
    train_cmd.add_argument("--stub", action="store_true")
    train_cmd.set_defaults(func=_cmd_train)

    score_cmd = commands.add_parser("score", help="Score a locked checkpoint on the shared panel")
    score_cmd.add_argument("--group", required=True, choices=("group1", "group2"))
    score_cmd.add_argument("--checkpoint", required=True)
    score_cmd.add_argument("--out", required=True)
    score_cmd.add_argument("--batch-size", type=int, default=16)
    score_cmd.add_argument("--latency-frames", type=int, default=0)
    score_cmd.add_argument("--leads", default=None)
    score_cmd.add_argument("--stub", action="store_true")
    score_cmd.set_defaults(func=_cmd_score)

    aging = commands.add_parser("aging", help="Score the pure-aging curve")
    aging.add_argument("--checkpoint", required=True)
    aging.add_argument("--out", required=True)
    aging.add_argument("--batch-size", type=int, default=16)
    aging.add_argument("--age-aware", action="store_true",
                       help="Encode the true age (default: snapshot looks current, like group 1)")
    aging.add_argument("--stub", action="store_true")
    aging.set_defaults(func=_cmd_aging)

    latency = commands.add_parser("latency", help="Measure batch=1 latency")
    latency.add_argument("--checkpoint", required=True)
    latency.add_argument("--out", required=True)
    latency.add_argument("--group", default="group1", choices=("group1", "group2", "aging"))
    latency.add_argument("--frames", type=int, default=40)
    latency.add_argument("--stub", action="store_true")
    latency.set_defaults(func=_cmd_latency)

    verify = commands.add_parser("verify", help="Causality and contract checks")
    verify.add_argument("--checkpoint", required=True)
    verify.add_argument("--out", required=True)
    verify.add_argument("--stub", action="store_true")
    verify.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
