"""Regressions in complex AR conventions, the 24th lag and map-level inference."""
import unittest

import numpy as np
import torch

from d2d_history.baseline_predictor import forecasts
from d2d_history.forecast_encoding import ForecastEncoding, ar_forecast
from d2d_history.model import HistoryTokenizer
from d2d_history.statistics import paired_maps


class HistoryStudyTests(unittest.TestCase):
    def test_ar_matches_four_port_numpy_recurrence_including_zero_links(self):
        generator = torch.Generator().manual_seed(30)
        data = torch.randn(1,24,8,8,4,dtype=torch.complex64,generator=generator)
        data[:,:,0,1] = 0
        for k in (1,4,8,16,24):
            h = data[:,-k:]
            expected = forecasts(h.numpy(),k//2,.001)
            np.testing.assert_allclose(ar_forecast(h).numpy(),expected,rtol=2e-6,atol=1e-7)

    def test_no_lag_cropped_when_appending_to_full_window(self):
        torch.manual_seed(101)
        encoder = ForecastEncoding(HistoryTokenizer(32))
        window = torch.randn(1,24,8,8,4,dtype=torch.complex64,requires_grad=True)
        tokens = encoder(window,torch.ones(1,8),torch.ones(1))
        deriv = torch.autograd.grad(tokens.square().sum(),window)[0]
        self.assertTrue((deriv.abs().sum((0,2,3,4)) > 0).all())

    def test_average_seeds_then_resample_whole_maps_within_stratum(self):
        baseline = {k:20. for k in range(12)}
        labels = {k:'A' if k<6 else 'B' for k in baseline}
        seeds = [{k:20.+s+(3 if k<6 else -1) for k in baseline} for s in (-1,0,1)]
        result = paired_maps(seeds,baseline,labels)
        self.assertEqual(result['ci95'], [1.,1.])
        self.assertEqual(result['gain_pct'], 5.)
        with self.assertRaises(ValueError):
            paired_maps([seeds[0],{0:20.}],baseline,labels)
