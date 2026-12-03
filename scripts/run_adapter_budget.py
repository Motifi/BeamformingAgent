"""Controlled LoRA and training-duration experiment on the registered LFM development panel."""
import gc
import json

import torch

from d2d_beamforming.simulation import ROOT, panel
from d2d_inkling.schema import ModelConfig, TrainConfig
from d2d_inkling.train import train


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Use the study's CUDA training environment")
    torch.set_num_threads(2)
    for split in ("train", "dev"):
        panel(split).verified_entries()
    destination = ROOT / "results/lfm2-230m/studies/adapter-budget-v1"
    stats = {}
    for seed in (0, 1):
        cfg = TrainConfig(seed=seed, maps_train=160, batch_frames=4, optimizer="adamw",
                          stage1_steps=192, stage2_steps=320, eval_steps=64,
                          warmup_steps=0, log_every=64)
        model_cfg = ModelConfig(role_init_scale=0.02)
        for arm, adapters in (("frozen", False), ("lora", True)):
            out = destination / arm / f"seed-{seed}"
            if (out / "train-summary.json").is_file():
                curve = json.loads((out / "train-curve.json").read_bytes())
                if (curve["train_config"] != cfg.to_dict() or curve["stage2_adapters"] != adapters
                        or curve["evaluations"][-1]["total_steps"] != 512
                        or not (out / "checkpoint-final.pt").is_file()):
                    raise ValueError(f"Existing result has a different setup in {out}")
                continue
            print(f"Starting {arm}, seed {seed}", flush=True)
            model, _ = train(cfg, model_cfg, out, backbone_name="lfm2-230m",
                             standardizer_cache=stats, stage2_adapters=adapters)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
