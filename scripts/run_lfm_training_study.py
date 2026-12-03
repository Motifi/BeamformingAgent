"""Paired development study of role initialization, optimizer, and training map count."""
import argparse
import gc
import json
from pathlib import Path

import torch

from d2d_beamforming.simulation import ROOT, dataset_root, panel
from d2d_inkling.schema import ModelConfig, TrainConfig
from d2d_inkling.train import train


ARMS = (
    ("balanced-adamw-160", 0.02, "adamw", 160),
    ("original-adamw-160", None, "adamw", 160),
    ("balanced-muon-160", 0.02, "muon", 160),
    ("balanced-adamw-40", 0.02, "adamw", 40),
)


def run(output: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("The paired LFM study requires a CUDA device.")
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        panel(split).verified_entries()
    standardizers = {}
    for seed in (0, 1):
        for arm, scale, optimizer, maps in ARMS:
            directory = output / arm / f"seed-{seed}"
            model_config = ModelConfig(role_init_scale=scale)
            cfg = TrainConfig(seed=seed, maps_train=maps, optimizer=optimizer, batch_frames=4,
                              stage1_steps=192, stage2_steps=64, eval_steps=64,
                              warmup_steps=0, log_every=32)
            protocol = dict(backbone="lfm2-230m", data_root=str(dataset_root()),
                            train=cfg.to_dict(), model_request=model_config.to_dict(),
                            train_panel=panel("train").id, dev_panel=panel("dev").id)
            directory.mkdir(parents=True, exist_ok=True)
            registration = directory / "study-config.json"
            if registration.exists() and json.loads(registration.read_bytes()) != protocol:
                raise ValueError(f"Different protocol already registered in {directory}")
            registration.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
            curve_file = directory / "train-curve.json"
            if (directory / "train-summary.json").exists() and curve_file.exists():
                curve = json.loads(curve_file.read_bytes())
                if ([item["total_steps"] for item in curve["evaluations"]] == [64, 128, 192, 256]
                        and (directory / "checkpoint-final.pt").exists()):
                    print(f"Completed previously: {arm} seed {seed}", flush=True)
                    continue
            print(f"Starting {arm} seed {seed}", flush=True)
            model, _ = train(cfg, model_config, directory, backbone_name="lfm2-230m",
                             standardizer_cache=standardizers)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/lfm2-230m/studies/architecture-optimizer-v1")
    run(parser.parse_args().output)
