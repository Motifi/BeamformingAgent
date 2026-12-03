"""Controlled link-role initialization and compatibility with archived task weights."""
from pathlib import Path
import tempfile
import unittest

import torch

from d2d_inkling.backbone import BackboneStub
from d2d_inkling.model import InklingBeamformer, load_checkpoint, save_checkpoint
from d2d_inkling.schema import ModelConfig


def fresh_model(scale):
    config = ModelConfig(hidden=16, event_dim=12, link_dim=12, query_dim=8,
                         readout_dim=12, role_init_scale=scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        return InklingBeamformer(config, BackboneStub(hidden=config.hidden))


class LinkRoleInitialization(unittest.TestCase):
    def test_only_link_role_tables_change_at_fixed_seed(self):
        default = fresh_model(None).state_dict()
        scaled = fresh_model(0.02).state_dict()
        tables = {"tokenizer.rx_role_embed.weight", "tokenizer.tx_role_embed.weight",
                  "tokenizer.direct_cross_embed.weight"}
        self.assertEqual(default.keys(), scaled.keys())
        self.assertTrue(tables <= default.keys())
        for key, value in default.items():
            expected = value * 0.02 if key in tables else value
            self.assertTrue(torch.equal(scaled[key], expected), key)

    def test_current_and_legacy_checkpoint_restore_task_tensors(self):
        with tempfile.TemporaryDirectory() as work:
            for scale in (None, 0.02):
                with self.subTest(scale=scale):
                    model = fresh_model(scale)
                    path = save_checkpoint(Path(work) / "test.pt", model, {})
                    if scale is None:
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                        del payload["model_config"]["role_init_scale"]
                        torch.save(payload, path)
                    restored, _ = load_checkpoint(path, backbone=BackboneStub(hidden=16))
                    self.assertEqual(restored.config.role_init_scale, scale)
                    for section, tensors in model.task_state().items():
                        saved = restored.task_state()[section]
                        self.assertEqual(tensors.keys(), saved.keys())
                        for key, expected in tensors.items():
                            self.assertTrue(torch.equal(saved[key], expected), key)


if __name__ == "__main__":
    unittest.main()
