import unittest

import torch
from torch import nn

from d2d_history.model import HistoryBeamformer, HistoryConfig, snapshot_features
from d2d_history.model_range import check_initial_scale


class NumericDecoder(nn.Module):
    """Small pointwise stand-in for unit tests. Actual LFM is audited in each run."""
    hidden = 32

    def forward(self, embeds):
        return torch.cumsum(embeds, dim=1)


class HistoryModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.h = 1e-5 * torch.randn(2, 4, 8, 8, 4, dtype=torch.complex64)
        self.h[0, 1, 5, 3] = 0
        self.noise = torch.tensor([1e-14, 2e-14])
        self.weights = torch.rand(2, 8)
        self.model = HistoryBeamformer(HistoryConfig(4), NumericDecoder())

    def test_all_complex_entries_recoverable(self):
        features = snapshot_features(self.h, self.noise)
        mag = (torch.expm1(features[..., 8:9]*12) * self.noise[:,None,None,None,None] / 1e-4).sqrt()
        torch.testing.assert_close(torch.complex(features[..., :4], features[..., 4:8])*mag, self.h,
                                   atol=1e-11, rtol=3e-6)

    def test_order_relabeling_and_actual_spatial_head(self):
        w, gram = self.model(self.h,self.weights,self.noise,return_gram=True)
        power = w.abs().square().sum(-1)
        torch.testing.assert_close(power,torch.full_like(power,1e-4),rtol=3e-5,atol=1e-10)
        order = torch.tensor([5,0,4,6,1,3,7,2])
        relabeled, g2 = self.model(self.h[:,:,order][:,:,:,order], self.weights[:,order], self.noise,
                                   return_gram=True)
        torch.testing.assert_close(w[:,order], relabeled)
        torch.testing.assert_close(gram[:,order][:,:,order],g2)
        self.assertTrue(torch.all(torch.linalg.eigvalsh(gram) > -1e-5))
        trace = gram.diagonal(dim1=-2,dim2=-1).sum(-1).real
        torch.testing.assert_close(trace,torch.ones_like(trace))
        self.assertFalse(torch.equal(w,self.model(self.h.flip(1),self.weights,self.noise)))

    def test_extended_scale_has_matched_start_and_finite_dynamic_range(self):
        original = self.model(self.h, self.weights, self.noise)
        initial = check_initial_scale(self.model)
        self.assertAlmostEqual(initial["control_ds_dz"], initial["variant_ds_dz"], places=7)
        transformed = self.model(self.h, self.weights, self.noise)
        torch.testing.assert_close(transformed, original, rtol=5e-5, atol=1e-8)
        logits = torch.tensor([-100., 0., 30., 100.], requires_grad=True)
        s = self.model.head.link_head.log_scale(logits).exp()
        self.assertTrue(torch.all(s[1:] > s[:-1]))
        self.assertGreater(s[-1].item(), 1e5)
        self.assertTrue(torch.isfinite(torch.autograd.grad(s.sum(),logits)[0]).all())


if __name__ == "__main__":
    unittest.main()
