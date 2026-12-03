"""Check both decoder families through fitting, checkpoint reload and physical scoring."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from d2d_inkling.data import RouteTrajectory
from d2d_inkling.schema import ROOT, ModelConfig, TrainConfig
from d2d_inkling.score import load_model, score
from d2d_inkling.small_backbone import SmallBackbone
from d2d_inkling.train import train


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs Transformers decoders")
class SmallDecoderIntegration(unittest.TestCase):
    def test_both_decoders_train_and_score_with_the_recorded_base(self):
        from transformers import AutoModel, Lfm2Config, Qwen3Config

        small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=5,
                     num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
        configs = {
            "delphi-273m": Qwen3Config(**small, head_dim=8),
            "lfm2-230m": Lfm2Config(**small, full_attn_idxs=[0, 1, 3, 4], block_multiple_of=8),
        }
        trajectory = RouteTrajectory(ROOT / "data/corpus/map-2000-route-0.npz")
        frame = trajectory.frame_input(24)
        cfg = TrainConfig(maps_train=1, first_decision=24, last_decision=24,
                          stage1_steps=1, stage2_steps=1, batch_frames=1)
        with tempfile.TemporaryDirectory() as work:
            for name, config in configs.items():
                with self.subTest(name=name):
                    # Stand in for immutable pretrained files with identical tiny CPU weights.
                    def load(selected):
                        self.assertEqual(selected, name)
                        with torch.random.fork_rng(devices=[]):
                            torch.manual_seed(12)
                            base = AutoModel.from_config(config)
                        return SmallBackbone(name, "test-revision", base)

                    out = Path(work) / name
                    with patch.object(SmallBackbone, "load", side_effect=load), patch(
                        "torch.cuda.is_available", return_value=False
                    ):
                        model, _ = train(cfg, ModelConfig(readout_dim=16), out, backbone_name=name)
                        final = out / "checkpoint-final.pt"
                        restored = load_model(final)
                        self.assertEqual(restored.config.hidden, config.hidden_size)
                        self.assertEqual(len(restored.backbone.lora_parameters()), 32)
                        np.testing.assert_array_equal(model.eval().beam(frame)[0], restored.eval().beam(frame)[0])
                        with self.assertRaisesRegex(ValueError, "requested inkling"):
                            load_model(final, backbone_name="inkling")
                        summary = score(final, "dev", out, max_routes=1, batch_size=8)
                        self.assertEqual(summary["frames"], 39)
                        self.assertEqual(summary["registered_frames"], 624)
                        self.assertEqual(summary["panel_scope"], "route_prefix")
                        self.assertEqual(summary["pilot_event_slots"], 4)
                        self.assertEqual(summary["max_delivered_pilots_per_link"], 5)
                        self.assertFalse((out / "beam-records-dev.npz").exists())
                        self.assertTrue(np.isfinite(summary["mean_wsr_bit_s_hz"]))
                        self.assertEqual(summary["backbone"], name)


if __name__ == "__main__":
    unittest.main()
