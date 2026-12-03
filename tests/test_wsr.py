"""Parity and gradient tests for the differentiable WSR loss (CPU only)."""
import unittest

import numpy as np
import torch

from d2d_beamforming.metrics import score_physical
from d2d_inkling.schema import N_RX, N_TX, TX_POWER
from d2d_inkling.wsr import wsr_loss, wsr_terms

# System constant of the shipped scenes; channel magnitudes use the scenes' 1e-3 scale.
NOISE_W = 2.0066945934687534e-14
CHANNEL_SCALE = 1e-3


def random_channel(batch: int, seed: int) -> np.ndarray:
    """Complex [batch, 8, 8, 4] channel at the real-data magnitude scale."""
    rng = np.random.default_rng(seed)
    parts = rng.standard_normal((2, batch, N_RX, N_TX, 4))
    return (parts[0] + 1j * parts[1]) * (CHANNEL_SCALE / np.sqrt(2.0))


def unit_power_beam(batch: int, seed: int) -> np.ndarray:
    """Complex [batch, 8, 4] beam with each Tx row at exactly TX_POWER."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((batch, N_TX, 4)) + 1j * rng.standard_normal((batch, N_TX, 4))
    return raw / np.linalg.norm(raw, axis=-1, keepdims=True) * np.sqrt(TX_POWER)


def random_weights(batch: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((batch, N_RX)) + 0.5


class ParityTests(unittest.TestCase):
    """wsr_terms must match the physical reference scorer on identical inputs."""

    def test_parity_float64(self):
        h = random_channel(4, 10)
        w = unit_power_beam(4, 11)
        weights = random_weights(4, 12)
        rates, wsr = wsr_terms(torch.from_numpy(h), torch.from_numpy(w),
                               torch.from_numpy(weights), NOISE_W)
        ref_rates, ref_wsr, _ = score_physical(h, w, weights, NOISE_W)
        self.assertEqual(rates.dtype, torch.float64)
        np.testing.assert_allclose(rates.numpy(), ref_rates, rtol=2e-10, atol=1e-12)
        np.testing.assert_allclose(wsr.numpy(), ref_wsr, rtol=2e-10, atol=1e-12)

    def test_parity_complex64(self):
        # float32 assembly of the noise-normalized powers: documented looser tolerance.
        h = random_channel(3, 20).astype(np.complex64)
        w = unit_power_beam(3, 21).astype(np.complex64)
        weights = random_weights(3, 22).astype(np.float32)
        rates, wsr = wsr_terms(torch.from_numpy(h), torch.from_numpy(w),
                               torch.from_numpy(weights), NOISE_W)
        ref_rates, ref_wsr, _ = score_physical(h, w, weights, NOISE_W)
        self.assertEqual(rates.dtype, torch.float32)
        np.testing.assert_allclose(rates.numpy(), ref_rates, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(wsr.numpy(), ref_wsr, rtol=1e-5, atol=1e-7)

    def test_no_conjugation(self):
        # Phase-structured channel: conjugating h changes the physical inner product,
        # so exact parity with the plain-einsum reference proves no conjugation happens.
        rng = np.random.default_rng(30)
        phase = rng.uniform(0.0, 2.0 * np.pi, (2, N_RX, N_TX, 4))
        h = (rng.random((2, N_RX, N_TX, 4)) * CHANNEL_SCALE) * np.exp(1j * phase)
        w = unit_power_beam(2, 31)
        weights = random_weights(2, 32)
        rates, wsr = wsr_terms(torch.from_numpy(h), torch.from_numpy(w),
                               torch.from_numpy(weights), NOISE_W)
        ref_rates, ref_wsr, _ = score_physical(h, w, weights, NOISE_W)
        np.testing.assert_allclose(rates.numpy(), ref_rates, rtol=2e-10, atol=1e-12)
        np.testing.assert_allclose(wsr.numpy(), ref_wsr, rtol=2e-10, atol=1e-12)
        # The comparison has teeth: a conjugating implementation would differ visibly.
        _, wsr_conj = wsr_terms(torch.from_numpy(h.conj()), torch.from_numpy(w),
                                torch.from_numpy(weights), NOISE_W)
        self.assertGreater(np.abs(wsr_conj.numpy() - ref_wsr).max(), 1e-3)


class ShapeAndLossTests(unittest.TestCase):
    def test_shapes_and_broadcast_weights(self):
        h = torch.from_numpy(random_channel(3, 40).astype(np.complex64))
        w = torch.from_numpy(unit_power_beam(3, 41).astype(np.complex64))
        batched = torch.from_numpy(random_weights(3, 42).astype(np.float32))
        rates, wsr = wsr_terms(h, w, batched, NOISE_W)
        self.assertEqual(tuple(rates.shape), (3, N_RX))
        self.assertEqual(tuple(wsr.shape), (3,))
        shared = torch.from_numpy(np.ones(N_RX, dtype=np.float32))
        rates_shared, wsr_shared = wsr_terms(h, w, shared, NOISE_W)
        self.assertEqual(tuple(wsr_shared.shape), (3,))
        np.testing.assert_allclose(wsr_shared.numpy(), rates_shared.numpy().sum(-1), rtol=1e-6)

    def test_wsr_loss_is_negative_mean(self):
        h = torch.from_numpy(random_channel(2, 50))
        w = torch.from_numpy(unit_power_beam(2, 51))
        weights = torch.from_numpy(random_weights(2, 52))
        loss = wsr_loss(h, w, weights, NOISE_W)
        rates, wsr = wsr_terms(h, w, weights, NOISE_W)
        self.assertEqual(loss.ndim, 0)
        self.assertLess(float(loss), 0.0)
        self.assertAlmostEqual(float(loss), -float(wsr.mean()), places=12)

    def test_rejects_bad_inputs(self):
        h = torch.from_numpy(random_channel(2, 60).astype(np.complex64))
        w = torch.from_numpy(unit_power_beam(2, 61).astype(np.complex64))
        weights = torch.rand(2, N_RX)
        with self.assertRaises(ValueError):
            wsr_terms(h.real, w, weights, NOISE_W)          # h must be complex
        with self.assertRaises(ValueError):
            wsr_terms(h[:, :4], w, weights, NOISE_W)         # wrong Rx axis
        with self.assertRaises(ValueError):
            wsr_terms(h, w[:1], weights, NOISE_W)             # batch mismatch
        with self.assertRaises(ValueError):
            wsr_terms(h, w, torch.rand(3, N_RX), NOISE_W)    # wrong weights batch
        with self.assertRaises(ValueError):
            wsr_terms(h, w, weights, 0.0)                    # noise must be positive


class GradientTests(unittest.TestCase):
    def test_gradient_flows_to_w(self):
        gen = torch.Generator().manual_seed(70)
        real = torch.randn(2, N_RX, N_TX, 4, generator=gen)
        imag = torch.randn(2, N_RX, N_TX, 4, generator=gen)
        h = torch.complex(real, imag) * (CHANNEL_SCALE / 2.0 ** 0.5)
        raw = torch.complex(torch.randn(2, N_TX, 4, generator=gen),
                            torch.randn(2, N_TX, 4, generator=gen))
        w = (raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
             * torch.sqrt(torch.tensor(TX_POWER))).requires_grad_(True)
        weights = torch.rand(2, N_RX, generator=gen) + 0.5
        loss = wsr_loss(h, w, weights, NOISE_W)
        loss.backward()
        self.assertIsNotNone(w.grad)
        self.assertTrue(torch.isfinite(w.grad).all())
        # Every Tx row is used: its own signal plus interference at the other Rx.
        self.assertGreater(float(w.grad.abs().max()), 0.0)
        per_tx = w.grad.abs().sum(dim=(0, 2))
        self.assertTrue(bool((per_tx > 0).all()))


if __name__ == "__main__":
    unittest.main()
