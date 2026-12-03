"""Verify stage ownership and physical updates for AdamW and the Muon comparison."""
import copy
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from d2d_inkling.model import InklingBeamformer
from d2d_inkling.optimizers import build_optimizer
from d2d_inkling.schema import ModelConfig


class AdapterBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(16, 16).requires_grad_(False)
        self.lora = nn.Linear(16, 2, bias=False)

    def lora_parameters(self):
        return self.lora.parameters()


class BeamformerOptimizers(unittest.TestCase):
    def setUp(self):
        self.model = InklingBeamformer(
            ModelConfig(hidden=16, event_dim=8, link_dim=16, query_dim=8, readout_dim=16),
            AdapterBackbone())
        self.cfg = SimpleNamespace(optimizer="adamw", task_lr=3e-4, lora_lr=1e-4, weight_decay=0.0)

    def test_adamw_matches_existing_update_in_each_stage(self):
        for use_adapters in (False, True):
            with self.subTest(use_adapters=use_adapters):
                model = copy.deepcopy(self.model)
                reference = copy.deepcopy(self.model)
                groups = [{"params": reference.task_parameters(), "lr": self.cfg.task_lr}]
                if use_adapters:
                    groups.append({"params": reference.lora_parameters(), "lr": self.cfg.lora_lr})
                expected = torch.optim.AdamW(groups, weight_decay=self.cfg.weight_decay)
                actual = build_optimizer(model, self.cfg, use_adapters)
                for step in (1.0, -0.5):
                    for p, q in zip(model.parameters(), reference.parameters()):
                        if p.requires_grad:
                            p.grad = torch.full_like(p, step)
                            q.grad = p.grad.clone()
                    actual.step()
                    expected.step()
                    for p, q in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(p, q, rtol=0, atol=0)

    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "needs torch.optim.Muon")
    def test_muon_updates_only_selected_hidden_weights_and_adamw_updates_the_rest(self):
        self.cfg.optimizer = "muon"
        self.cfg.weight_decay = 0.02
        for use_adapters in (False, True):
            with self.subTest(use_adapters=use_adapters):
                model = copy.deepcopy(self.model)
                before = {name: p.detach().clone() for name, p in model.named_parameters()}
                opt = build_optimizer(model, self.cfg, use_adapters)
                groups = {g["group"]: g for g in opt.describe()["groups"]}
                self.assertEqual(groups["task_hidden"]["optimizer"], "Muon")
                self.assertEqual(groups["task_hidden"]["adjust_lr_fn"], "match_rms_adamw")
                self.assertEqual(set(groups["task_hidden"]["parameter_names"]), {
                    "tokenizer.event_mlp.2.weight", "tokenizer.link_mlp.0.weight", "solver.trunk.2.weight"})
                self.assertEqual(groups["task"]["optimizer"], "AdamW")
                if use_adapters:
                    self.assertEqual(groups["lora"]["optimizer"], "AdamW")
                    self.assertEqual(groups["lora"]["lr"], self.cfg.lora_lr)
                self.assertEqual(groups["task_hidden"]["lr"], self.cfg.task_lr)
                self.assertTrue(all(g["weight_decay"] == self.cfg.weight_decay for g in groups.values()))
                names = [name for g in groups.values() for name in g["parameter_names"]]
                expected = {name for name, _ in model.named_parameters() if name.startswith(("solver.", "tokenizer."))}
                if use_adapters:
                    expected.add("backbone.lora.weight")
                self.assertEqual(len(names), len(expected))
                self.assertEqual(set(names), expected)
                gen = torch.Generator().manual_seed(17)
                for p in model.parameters():
                    if p.requires_grad:
                        p.grad = torch.randn(p.shape, generator=gen)
                opt.step()
                opt.zero_grad(set_to_none=True)
                for name, p in model.named_parameters():
                    with self.subTest(name=name):
                        self.assertTrue(torch.isfinite(p).all())
                        self.assertEqual(bool(torch.any(p != before[name])), name in expected)
                        if name in expected:
                            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
