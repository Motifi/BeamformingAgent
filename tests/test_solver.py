"""Solver head contract tests: output, init, fallbacks, failures, gradients (CPU only)."""
import math
import unittest

import torch

from d2d_inkling.schema import N_PORT, N_RX, N_TOKEN, N_TX, HIDDEN, TX_POWER, ModelConfig
from d2d_inkling.solver import (
    SolverArithmeticError,
    SolverHead,
    _direction_fallback,
    _finalize_beams,
    _hermitian_solve,
    _unit_columns,
)
from d2d_inkling.wsr import wsr_terms

NOISE_W = 2.0066945934687534e-14
CHANNEL_SCALE = 1e-3
BATCH = 2


def random_hidden(batch: int = BATCH, seed: int = 0, requires_grad: bool = False) -> torch.Tensor:
    hidden = torch.randn(batch, N_TOKEN, HIDDEN, generator=torch.Generator().manual_seed(seed))
    return hidden.requires_grad_(requires_grad)


def synthetic_channel(batch: int = BATCH, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    real = torch.randn(batch, N_RX, N_TX, N_PORT, generator=gen)
    imag = torch.randn(batch, N_RX, N_TX, N_PORT, generator=gen)
    return torch.complex(real, imag) * (CHANNEL_SCALE / math.sqrt(2.0))


def per_tx_power(w: torch.Tensor) -> torch.Tensor:
    return (w.real.square() + w.imag.square()).sum(-1)


class OutputContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.head = SolverHead(ModelConfig()).eval()
        self.w, self.diagnostics = self.head(random_hidden())

    def test_output_shape_dtype_and_power(self):
        self.assertEqual(tuple(self.w.shape), (BATCH, N_TX, N_PORT))
        self.assertEqual(self.w.dtype, torch.complex64)
        target = torch.full_like(per_tx_power(self.w), TX_POWER)
        self.assertTrue(torch.allclose(per_tx_power(self.w), target, rtol=3e-5, atol=1e-10))
        self.assertTrue(self.diagnostics["power_ok"])
        self.assertEqual(self.diagnostics["fallback_directions"], 0)
        self.assertEqual(self.diagnostics["failures"], [])

    def test_diagnostics_fields(self):
        diagnostics = self.diagnostics
        self.assertEqual(diagnostics["price"].shape, (BATCH, N_RX))
        self.assertEqual(diagnostics["lambdas"].shape, (BATCH, N_TX))
        self.assertEqual(diagnostics["scales"].shape, (BATCH, N_RX, N_TX))
        self.assertEqual(diagnostics["rho"].shape, (BATCH, N_RX, N_TX))
        cond = diagnostics["condition_numbers"]
        self.assertEqual(cond.dtype, torch.float64)
        self.assertEqual(tuple(cond.shape), (BATCH, N_TX))
        self.assertTrue(bool(torch.isfinite(cond).all()))
        self.assertTrue(bool((cond >= 1.0).all()))
        self.assertEqual(diagnostics["ridge_retries"], 0)

    def test_system_hermitian_positive_definite(self):
        system = self.diagnostics["A"]
        self.assertTrue(torch.allclose(system, system.mH, rtol=1e-5, atol=1e-7))
        cholesky_diag = self.diagnostics["cholesky_diag"]
        self.assertEqual(tuple(cholesky_diag.shape), (BATCH, N_TX, N_PORT))
        self.assertTrue(bool((cholesky_diag > 0).all()))
        _, info = torch.linalg.cholesky_ex(system)
        self.assertTrue(bool((info == 0).all()))


class InitBehaviorTests(unittest.TestCase):
    def test_untrained_defaults(self):
        torch.manual_seed(1)
        head = SolverHead(ModelConfig()).eval()
        with torch.no_grad():
            _, diagnostics = head(random_hidden(seed=3))
        # Prices: zero logits give a_r = price_scale / 8 = 1 exactly.
        self.assertLess(float((diagnostics["price"] - 1.0).abs().max()), 1e-4)
        # Lambdas: sigmoid bias maps to lambda = 1.
        self.assertLess(float((diagnostics["lambdas"] - 1.0).abs().max()), 0.02)
        # Links: s ~ 0.1 on the cross links (diagonal is unused and stays 0), rho = 1/2.
        off = ~torch.eye(N_RX, dtype=torch.bool)
        self.assertTrue(bool(((diagnostics["scales"][:, off] > 0.05)
                              & (diagnostics["scales"][:, off] < 0.2)).all()))
        self.assertTrue(bool(((diagnostics["rho"][:, off] > 0.0)
                              & (diagnostics["rho"][:, off] < 1.0)).all()))
        self.assertEqual(float(diagnostics["scales"][:, ~off].abs().max()), 0.0)
        # Tiny random direction biases: no near-zero solutions, no fallbacks.
        self.assertEqual(diagnostics["fallback_directions"], 0)
        self.assertEqual(diagnostics["failures"], [])


class FallbackTests(unittest.TestCase):
    def test_direction_fallback_helper(self):
        eye = torch.eye(N_PORT, dtype=torch.complex64)
        zero = torch.zeros(2, N_RX, N_PORT, dtype=torch.complex64)
        self.assertTrue(torch.equal(_direction_fallback(zero), eye[0].expand(2, N_RX, N_PORT)))
        peaked = zero[:1, :1].clone()
        peaked[..., 2] = 5.0
        self.assertTrue(torch.equal(_direction_fallback(peaked), eye[2][None, None]))
        tied = zero[:1, :1].clone()
        tied[..., 1] = 3.0
        tied[..., 3] = 3.0
        self.assertTrue(torch.equal(_direction_fallback(tied), eye[1][None, None]))

    def test_finalize_beams_fallback(self):
        zero_u = torch.zeros(2, N_RX, N_PORT, dtype=torch.complex64)
        zero_d = torch.zeros(2, N_RX, N_PORT, dtype=torch.complex64)
        w, count = _finalize_beams(zero_u, zero_d)
        expected = torch.eye(N_PORT, dtype=torch.complex64)[0] * math.sqrt(TX_POWER)
        self.assertEqual(count, 2 * N_RX)
        self.assertTrue(torch.equal(w, expected.expand(2, N_RX, N_PORT)))
        # Nonzero directions fall back to the argmax port, not e_0.
        d = zero_d.clone()
        d[..., 3] = 1.0
        w2, count2 = _finalize_beams(zero_u, d)
        expected2 = torch.eye(N_PORT, dtype=torch.complex64)[3] * math.sqrt(TX_POWER)
        self.assertEqual(count2, 2 * N_RX)
        self.assertTrue(torch.equal(w2, expected2.expand(2, N_RX, N_PORT)))
        # Healthy solutions never fall back and keep exact unit power.
        w3, count3 = _finalize_beams(torch.ones(2, N_RX, N_PORT, dtype=torch.complex64), d)
        self.assertEqual(count3, 0)
        target = torch.full_like(per_tx_power(w3), TX_POWER)
        self.assertTrue(torch.allclose(per_tx_power(w3), target, rtol=3e-5, atol=1e-10))

    def test_forward_fallback_with_zero_directions(self):
        # Zeroing the direction head gives u = A^-1 0 = 0 exactly: the deterministic
        # fallback must catch it, count it and still emit unit-power beams.
        torch.manual_seed(2)
        head = SolverHead(ModelConfig()).eval()
        with torch.no_grad():
            head.direction_head.weight.zero_()
            head.direction_head.bias.zero_()
        w, diagnostics = head(random_hidden(seed=4))
        expected = torch.eye(N_PORT, dtype=torch.complex64)[0] * math.sqrt(TX_POWER)
        self.assertEqual(diagnostics["fallback_directions"], BATCH * N_TX)
        self.assertTrue(torch.equal(w, expected.expand(BATCH, N_TX, N_PORT)))
        self.assertTrue(diagnostics["power_ok"])
        self.assertEqual(diagnostics["failures"], [])


class FailureReportingTests(unittest.TestCase):
    def test_singular_system_raises_with_pairs(self):
        # Zeroed assembly with no ridge: the retry cannot repair it, so the solve
        # must raise naming the failing (batch, tx) pairs, never return NaNs.
        system = torch.zeros(2, N_RX, N_PORT, N_PORT, dtype=torch.complex64)
        d = torch.ones(2, N_RX, N_PORT, dtype=torch.complex64)
        with self.assertRaises(ArithmeticError) as raised:
            _hermitian_solve(system, d, 0.0)
        message = str(raised.exception)
        self.assertIn("(0, 0)", message)
        self.assertIn("(1, 7)", message)
        failures = raised.exception.diagnostics["failures"]
        self.assertEqual(len(failures), 2 * N_TX)
        self.assertTrue(all(reason for _, _, reason in failures))

    def test_ridge_retry_recovers(self):
        system = torch.zeros(1, 1, N_PORT, N_PORT, dtype=torch.complex64)
        system[..., 0, 0] = 1.0
        system[..., 1, 1] = 1.0
        system[..., 2, 2] = 1.0                      # rank-deficient, PSD, singular
        d = torch.ones(1, 1, N_PORT, dtype=torch.complex64)
        u, cholesky_diag, retries = _hermitian_solve(system, d, 0.1)
        self.assertEqual(retries, 1)
        self.assertTrue(bool(torch.isfinite(u).all()))
        self.assertTrue(bool((cholesky_diag > 0).all()))
        expected = torch.tensor([1 / 1.1, 1 / 1.1, 1 / 1.1, 1 / 0.1], dtype=torch.complex64)
        self.assertTrue(torch.allclose(u, expected[None, None]))

    def test_nonfinite_beams_raise_with_diagnostics(self):
        torch.manual_seed(5)
        head = SolverHead(ModelConfig()).eval()
        with torch.no_grad():
            head.direction_head.bias.fill_(float("nan"))
        with self.assertRaises(SolverArithmeticError) as raised:
            head(random_hidden(batch=1, seed=6))
        self.assertIn("Non-finite", str(raised.exception))
        failures = raised.exception.diagnostics["failures"]
        self.assertEqual(len(failures), N_TX)
        batch, tx, reason = failures[0]
        self.assertEqual((batch, tx), (0, 0))
        self.assertIn("non-finite", reason)


class AutogradAndDeterminismTests(unittest.TestCase):
    def test_gram_direction_gradient_matches_finite_differences(self):
        direction = torch.tensor([[1 + 0.25j, -0.75 + 2j, 0.5 - 0.5j, -1j]],
                                 dtype=torch.complex128, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(_unit_columns, (direction,)))

    def test_wsr_beam_scale_gradient_matches_finite_difference(self):
        torch.manual_seed(7)
        head = SolverHead(ModelConfig()).eval()
        hidden = random_hidden(batch=1, seed=8)
        channel = synthetic_channel(batch=1)
        weights = torch.ones(1, N_RX)
        noise = TX_POWER * CHANNEL_SCALE ** 2
        bias = head.direction_head.bias
        initial_bias = bias.detach().clone()

        def loss():
            w, _ = head(hidden)
            return -wsr_terms(channel, w, weights, noise)[1].mean()

        (gradient,) = torch.autograd.grad(loss(), bias)
        # At initialization the direction weights are zero, so scaling the
        # bias scales all solved vectors while leaving the final beams fixed.
        delta = 0.01
        with torch.no_grad():
            bias.copy_(initial_bias * (1 + delta))
            upper = loss()
            bias.copy_(initial_bias * (1 - delta))
            lower = loss()
        finite_difference = ((upper - lower) / (2 * delta)).item()
        radial_gradient = torch.dot(gradient, initial_bias).item()
        self.assertAlmostEqual(finite_difference, 0.0, delta=1e-4)
        self.assertAlmostEqual(radial_gradient, finite_difference, delta=1e-4)

    def test_gradients_flow_to_all_heads_and_hidden(self):
        torch.manual_seed(7)
        head = SolverHead(ModelConfig())
        hidden = random_hidden(seed=8, requires_grad=True)
        w, _ = head(hidden)
        weights = torch.rand(BATCH, N_RX, generator=torch.Generator().manual_seed(9)) + 0.5
        rates, wsr = wsr_terms(synthetic_channel(), w, weights, NOISE_W)
        loss = -wsr.sum()
        loss.backward()
        for name, parameter in head.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
            self.assertGreater(float(parameter.grad.abs().max()), 0.0, name)
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(bool(torch.isfinite(hidden.grad).all()))
        self.assertGreater(float(hidden.grad.abs().max()), 0.0)

    def test_determinism_eval(self):
        torch.manual_seed(10)
        head = SolverHead(ModelConfig()).eval()
        hidden = random_hidden(seed=11)
        first, diag_first = head(hidden)
        second, diag_second = head(hidden)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(diag_first["fallback_directions"], diag_second["fallback_directions"])
        self.assertTrue(torch.equal(diag_first["condition_numbers"], diag_second["condition_numbers"]))

    def test_autocast_safety(self):
        # The head disables autocast internally, so a caller inside a bfloat16
        # region still gets complex64 beams with exact unit power (and the
        # integration layer calls it outside autocast regions as well).
        torch.manual_seed(12)
        head = SolverHead(ModelConfig()).eval()
        hidden = random_hidden(seed=13)
        outside, _ = head(hidden)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside, diagnostics = head(hidden)
        self.assertEqual(inside.dtype, torch.complex64)
        self.assertTrue(diagnostics["power_ok"])
        self.assertTrue(torch.equal(inside, outside))

    def test_hidden_shape_validation(self):
        torch.manual_seed(14)
        head = SolverHead(ModelConfig()).eval()
        with self.assertRaises(ValueError):
            head(torch.randn(3, N_TOKEN - 1, HIDDEN))
        with self.assertRaises(ValueError):
            head(torch.randn(3, N_TOKEN))


if __name__ == "__main__":
    unittest.main()
