"""CPU tests for the numeric event tokenizer (d2d_inkling.tokenizer)."""
import unittest

import numpy as np
import torch

from d2d_inkling.schema import (
    AGE,
    EVENT_FEATURE_DIM,
    HAS_PREV,
    HIDDEN,
    K_EVENTS,
    N_RX,
    N_TOKEN,
    N_TX,
    VALID,
    FrameInput,
    ModelConfig,
)
from d2d_inkling.tokenizer import EventStandardizer, EventTokenizer, collate_frames

DIFF_START, DIFF_END = 17, 35   # D_SHAPE..INTERVAL per the schema feature layout


def make_frame(seed, valid_prob=0.75, all_valid=False, unobserved=()):
    """Synthetic FrameInput: random features, realistic bits, arbitrary slot order."""
    rng = np.random.default_rng(seed)
    events = rng.normal(0.0, 1.0, (N_RX, N_TX, K_EVENTS, EVENT_FEATURE_DIM)).astype(np.float32)
    events[..., AGE] = rng.uniform(1.0, 40.0, (N_RX, N_TX, K_EVENTS)).astype(np.float32)
    valid = rng.random((N_RX, N_TX, K_EVENTS)) < valid_prob
    if all_valid:
        valid[:] = True
    for r, j in unobserved:
        valid[r, j] = False
    has_prev = np.zeros(valid.shape, dtype=bool)
    for t in range(K_EVENTS - 1):
        has_prev[..., t] = valid[..., t + 1:].any(-1)
    events[..., VALID] = valid
    events[..., HAS_PREV] = has_prev
    events[..., DIFF_START:DIFF_END] *= has_prev[..., None]
    weights = rng.uniform(0.5, 2.0, N_RX).astype(np.float32)
    order = rng.permutation(N_RX).astype(np.int64)
    return FrameInput(events=events, valid=valid, has_prev=has_prev,
                      observed=valid.any(-1), weights=weights, order=order)


def reference_transform(events, valid, has_prev, mean, std):
    """Direct float64 computation of the standardizer transform contract."""
    x = torch.from_numpy(np.ascontiguousarray(events)).to(torch.float64)
    v = torch.from_numpy(np.ascontiguousarray(valid))
    hp = torch.from_numpy(np.ascontiguousarray(has_prev))
    out = ((x - mean.to(torch.float64)) / std.to(torch.float64)) * v.unsqueeze(-1).to(torch.float64)
    out[..., DIFF_START:DIFF_END] *= hp.unsqueeze(-1).to(torch.float64)
    return out


class CollateFramesTest(unittest.TestCase):
    def test_shapes_dtypes_and_values(self):
        frames = [make_frame(1), make_frame(2)]
        batch = collate_frames(frames)
        self.assertEqual(set(batch), {"events", "valid", "has_prev", "observed", "weights"})
        self.assertEqual(batch["events"].shape, (2, N_RX, N_TX, K_EVENTS, EVENT_FEATURE_DIM))
        self.assertEqual(batch["valid"].shape, (2, N_RX, N_TX, K_EVENTS))
        self.assertEqual(batch["has_prev"].shape, (2, N_RX, N_TX, K_EVENTS))
        self.assertEqual(batch["observed"].shape, (2, N_RX, N_TX))
        self.assertEqual(batch["weights"].shape, (2, N_RX))
        self.assertEqual(batch["events"].dtype, torch.float32)
        self.assertEqual(batch["weights"].dtype, torch.float32)
        self.assertEqual(batch["valid"].dtype, torch.bool)
        self.assertEqual(batch["has_prev"].dtype, torch.bool)
        self.assertEqual(batch["observed"].dtype, torch.bool)
        np.testing.assert_array_equal(batch["events"].numpy(), np.stack([f.events for f in frames]))
        np.testing.assert_array_equal(batch["valid"].numpy(), np.stack([f.valid for f in frames]))
        np.testing.assert_array_equal(batch["weights"].numpy(), np.stack([f.weights for f in frames]))
        np.testing.assert_array_equal(batch["observed"].numpy(), np.stack([f.observed for f in frames]))


class EventStandardizerTest(unittest.TestCase):
    def test_fit_matches_direct_statistics(self):
        frames = [make_frame(s) for s in (3, 4, 5)]
        std = EventStandardizer()
        for f in frames:
            std.fit(f.events, f.valid)
        std.finalize()
        rows = np.concatenate([f.events[f.valid] for f in frames], axis=0).astype(np.float64)
        got_mean, got_std = std.mean.numpy(), std.std.numpy()
        feats = list(range(VALID))   # every feature except the bits 37/38
        np.testing.assert_allclose(got_mean[feats], rows.mean(0)[feats], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(got_std[feats], rows.std(0)[feats], rtol=1e-4, atol=1e-6)
        self.assertEqual(int(std.count), rows.shape[0])
        # The bit features are never standardized.
        self.assertEqual(got_mean[VALID], 0.0)
        self.assertEqual(got_std[VALID], 1.0)
        self.assertEqual(got_mean[HAS_PREV], 0.0)
        self.assertEqual(got_std[HAS_PREV], 1.0)

    def test_transform_contract(self):
        std = EventStandardizer()
        frames = [make_frame(6), make_frame(7)]
        for f in frames:
            std.fit(f.events, f.valid)
        std.finalize()
        for f in frames:
            out = std.transform(f.events, f.valid, f.has_prev)
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(out.shape, torch.from_numpy(f.events).shape)
            # Invalid slots are all-zero rows.
            invalid = torch.from_numpy(~f.valid)
            self.assertTrue(torch.equal(out[invalid], torch.zeros_like(out[invalid])))
            # Bits untouched on valid slots; diffs masked without an older observation.
            v, hp = torch.from_numpy(f.valid), torch.from_numpy(f.has_prev)
            self.assertTrue(out[..., VALID][v].eq(1.0).all())
            no_prev = v & ~hp
            self.assertTrue(torch.equal(out[..., DIFF_START:DIFF_END][no_prev],
                                        torch.zeros_like(out[..., DIFF_START:DIFF_END][no_prev])))
            self.assertGreater(out[..., DIFF_START:DIFF_END][v & hp].abs().max().item(), 0.0)
            expected = reference_transform(f.events, f.valid, f.has_prev, std.mean, std.std)
            torch.testing.assert_close(out, expected.float(), rtol=1e-5, atol=1e-6)

    def test_transform_reads_has_prev_feature_when_omitted(self):
        std = EventStandardizer()
        f = make_frame(8)
        for g in (make_frame(9), f):
            std.fit(g.events, g.valid)
        std.finalize()
        explicit = std.transform(f.events, f.valid, f.has_prev)
        implicit = std.transform(f.events, f.valid)
        self.assertTrue(torch.equal(explicit, implicit))

    def test_count_zero_passthrough(self):
        std = EventStandardizer()
        f = make_frame(10)
        std.fit(f.events, np.zeros_like(f.valid))   # no valid row at all
        std.finalize()
        self.assertEqual(int(std.count), 0)
        out = std.transform(f.events, f.valid, f.has_prev)
        expected = reference_transform(f.events, f.valid, f.has_prev,
                                       torch.zeros(EVENT_FEATURE_DIM),
                                       torch.ones(EVENT_FEATURE_DIM))
        torch.testing.assert_close(out, expected.float(), rtol=1e-6, atol=1e-6)

    def test_incremental_fit_matches_combined(self):
        a, b = make_frame(11), make_frame(12)
        split = EventStandardizer()
        split.fit(a.events, a.valid)
        split.fit(b.events, b.valid)
        split.finalize()
        combined = EventStandardizer()
        combined.fit(np.concatenate([a.events, b.events], axis=0),
                     np.concatenate([a.valid, b.valid], axis=0))
        combined.finalize()
        np.testing.assert_allclose(split.mean.numpy(), combined.mean.numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(split.std.numpy(), combined.std.numpy(), rtol=1e-4, atol=1e-6)
        self.assertEqual(int(split.count), int(combined.count))

    def test_fit_is_deterministic(self):
        s1, s2 = EventStandardizer(), EventStandardizer()
        for f in (make_frame(13), make_frame(14)):
            s1.fit(f.events, f.valid)
            s2.fit(f.events, f.valid)
        s1.finalize()
        s2.finalize()
        self.assertTrue(torch.equal(s1.mean, s2.mean))
        self.assertTrue(torch.equal(s1.std, s2.std))
        self.assertEqual(int(s1.count), int(s2.count))

    def test_state_dict_roundtrip(self):
        std = EventStandardizer()
        for f in (make_frame(15), make_frame(16)):
            std.fit(f.events, f.valid)
        std.finalize()
        other = EventStandardizer()
        other.load_state_dict(std.state_dict())
        self.assertTrue(torch.equal(other.mean, std.mean))
        self.assertTrue(torch.equal(other.std, std.std))
        self.assertEqual(int(other.count), int(std.count))
        # The Welford accumulators travel too, so an interrupted fit can resume.
        self.assertTrue(torch.equal(other.run_mean, std.run_mean))
        self.assertTrue(torch.equal(other.run_m2, std.run_m2))
        f = make_frame(17)
        torch.testing.assert_close(other.transform(f.events, f.valid, f.has_prev),
                                    std.transform(f.events, f.valid, f.has_prev))

    def test_reset_clears_statistics(self):
        std = EventStandardizer()
        for f in (make_frame(18),):
            std.fit(f.events, f.valid)
        std.finalize()
        std.reset()
        self.assertEqual(int(std.count), 0)
        self.assertTrue(torch.equal(std.mean, torch.zeros(EVENT_FEATURE_DIM)))
        self.assertTrue(torch.equal(std.std, torch.ones(EVENT_FEATURE_DIM)))
        self.assertTrue(torch.equal(std.run_mean,
                                     torch.zeros(EVENT_FEATURE_DIM, dtype=torch.float64)))


class EventTokenizerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = ModelConfig()
        self.tokenizer = EventTokenizer(self.config).eval()

    def _batch(self, *seeds, **kw):
        return collate_frames([make_frame(s, **kw) for s in seeds])

    def test_forward_shape_dtype_finite(self):
        out = self.tokenizer(self._batch(21, 22))
        self.assertEqual(out.shape, (2, N_TOKEN, HIDDEN))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_token_rms_matches_gamma(self):
        batch = self._batch(23)
        out = self.tokenizer(batch)
        rms = out.square().mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), rtol=0.0, atol=1e-4)
        with torch.no_grad():
            self.tokenizer.gamma.fill_(2.0)
        out = self.tokenizer(batch)
        rms = out.square().mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.full_like(rms, 2.0), rtol=0.0, atol=1e-4)

    def test_missing_link_changes_only_unobserved_links(self):
        frame = make_frame(24, valid_prob=0.9, unobserved=[(0, 1), (2, 5), (7, 3)])
        batch = collate_frames([frame])
        out1 = self.tokenizer(batch)
        with torch.no_grad():
            self.tokenizer.missing_link.add_(0.37)
        out2 = self.tokenizer(batch)
        changed = (out1 != out2).any(-1)[0]
        expected = torch.zeros(N_TOKEN, dtype=torch.bool)
        expected[:64] = torch.from_numpy(~frame.observed.reshape(-1))
        self.assertTrue(expected.any())
        self.assertTrue(torch.equal(changed, expected))

    def test_observed_gate_uses_observed_not_newest_slot(self):
        # Newest slot invalid but an older valid event exists: still an observed link.
        f = make_frame(40, all_valid=True)
        events, valid = f.events.copy(), f.valid.copy()
        valid[0, 0, 0] = False
        valid[1, 1, :] = False
        events[0, 0, 0, VALID] = 0.0
        events[1, 1, :, VALID] = 0.0
        frame = FrameInput(events=events, valid=valid, has_prev=f.has_prev.copy(),
                           observed=valid.any(-1), weights=f.weights, order=f.order)
        batch = collate_frames([frame])
        out1 = self.tokenizer(batch)
        with torch.no_grad():
            self.tokenizer.missing_link.add_(0.5)
        out2 = self.tokenizer(batch)
        changed = (out1 != out2).any(-1)[0].nonzero().flatten().tolist()
        self.assertEqual(changed, [1 * N_TX + 1])   # only the truly unobserved link (1, 1)

    def test_rate_weights_change_only_rx_query_tokens(self):
        batch = self._batch(25, 26)
        out1 = self.tokenizer(batch)
        out2 = self.tokenizer({**batch, "weights": batch["weights"] + 1.0})
        changed = (out1 != out2).any(-1)
        expected = torch.zeros(2, N_TOKEN, dtype=torch.bool)
        expected[:, 64:72] = True
        self.assertTrue(torch.equal(changed, expected))

    def test_role_embedding_layout(self):
        batch = collate_frames([make_frame(27)])
        base = self.tokenizer(batch)

        def moved(new):
            return set((base != new).any(-1)[0].nonzero().flatten().tolist())

        with torch.no_grad():
            self.tokenizer.rx_role_embed.weight[3] += 0.11
        self.assertEqual(moved(self.tokenizer(batch)),
                         set(range(3 * N_TX, 4 * N_TX)) | {64 + 3})
        base = self.tokenizer(batch)
        with torch.no_grad():
            self.tokenizer.tx_role_embed.weight[5] += 0.11
        self.assertEqual(moved(self.tokenizer(batch)),
                         {r * N_TX + 5 for r in range(N_RX)} | {72 + 5})
        base = self.tokenizer(batch)
        with torch.no_grad():
            self.tokenizer.direct_cross_embed.weight[1] += 0.11
        self.assertEqual(moved(self.tokenizer(batch)),
                         {i * N_TX + i for i in range(N_RX)})

    def test_history_order_matters(self):
        frame = make_frame(28, all_valid=True)   # four distinct events per link
        out1 = self.tokenizer(collate_frames([frame]))
        events2 = frame.events[:, :, ::-1].copy()
        valid2 = frame.valid[:, :, ::-1].copy()
        has_prev2 = np.zeros_like(valid2)
        for t in range(K_EVENTS - 1):
            has_prev2[..., t] = valid2[..., t + 1:].any(-1)
        events2[..., HAS_PREV] = has_prev2
        frame2 = FrameInput(events=events2, valid=valid2, has_prev=has_prev2,
                            observed=frame.observed, weights=frame.weights, order=frame.order)
        out2 = self.tokenizer(collate_frames([frame2]))
        self.assertGreater((out1[:, :64] - out2[:, :64]).abs().max().item(), 1e-6)
        # The permutation of the event history leaves the query tokens untouched.
        self.assertTrue(torch.equal(out1[:, 64:], out2[:, 64:]))

    def test_age_weighting_pool(self):
        # (a) With several valid events, the pool depends on tau.
        batch = collate_frames([make_frame(29, all_valid=True)])
        out_tau3 = self.tokenizer(batch)
        with torch.no_grad():
            self.tokenizer.tau.fill_(0.25)
        out_tau_quarter = self.tokenizer(batch)
        self.assertGreater((out_tau3 - out_tau_quarter).abs().max().item(), 1e-6)

        # (b) With exactly one valid event per link the pool weight normalizes to
        # one, so the output is exactly tau-invariant.
        rng = np.random.default_rng(31)
        events = rng.normal(0.0, 1.0, (N_RX, N_TX, K_EVENTS, EVENT_FEATURE_DIM)).astype(np.float32)
        events[..., AGE] = rng.uniform(1.0, 40.0, (N_RX, N_TX, K_EVENTS)).astype(np.float32)
        valid = np.zeros((N_RX, N_TX, K_EVENTS), dtype=bool)
        valid[..., 1] = True
        events[..., VALID] = valid
        events[..., HAS_PREV] = 0.0
        single = FrameInput(events=events, valid=valid, has_prev=np.zeros_like(valid),
                            observed=valid.any(-1), weights=np.ones(N_RX, np.float32),
                            order=np.arange(N_RX, dtype=np.int64))
        single_batch = collate_frames([single])
        out_single_a = self.tokenizer(single_batch)
        with torch.no_grad():
            self.tokenizer.tau.fill_(3.0)
        out_single_b = self.tokenizer(single_batch)
        self.assertTrue(torch.equal(out_single_a, out_single_b))

        # (c) The pool consumes the RAW AGE feature: shifting ages moves the output.
        multi = collate_frames([make_frame(32, all_valid=True)])
        out_ages = self.tokenizer(multi)
        shifted = {**multi, "events": multi["events"].clone()}
        shifted["events"][..., AGE] += 3.0
        out_shifted = self.tokenizer(shifted)
        self.assertGreater((out_ages - out_shifted).abs().max().item(), 1e-6)

    def test_gradients_finite_nonzero(self):
        batch = collate_frames([make_frame(33, valid_prob=0.85, unobserved=[(1, 2), (5, 0)]),
                                make_frame(34, valid_prob=0.7)])
        out = self.tokenizer(batch)
        out.sum().backward()
        params = {
            "event_mlp[0]": self.tokenizer.event_mlp[0].weight,
            "event_mlp[2]": self.tokenizer.event_mlp[2].weight,
            "link_mlp[0]": self.tokenizer.link_mlp[0].weight,
            "link_mlp[2]": self.tokenizer.link_mlp[2].weight,
            "missing_link": self.tokenizer.missing_link,
            "rx_role_embed": self.tokenizer.rx_role_embed.weight,
            "tx_role_embed": self.tokenizer.tx_role_embed.weight,
            "direct_cross_embed": self.tokenizer.direct_cross_embed.weight,
            "role_type_embed": self.tokenizer.role_type_embed.weight,
            "shared_query_base": self.tokenizer.shared_query_base,
            "weight_encoding[0]": self.tokenizer.weight_encoding[0].weight,
            "gamma": self.tokenizer.gamma,
            "tau": self.tokenizer.tau,
        }
        for name, param in params.items():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)

    def test_forward_is_deterministic(self):
        batch = self._batch(35, 36)
        out1 = self.tokenizer(batch)
        out2 = self.tokenizer(batch)
        self.assertTrue(torch.equal(out1, out2))
        out3 = self.tokenizer(self._batch(35, 36))
        self.assertTrue(torch.equal(out1, out3))

    def test_smoke_random_batch_with_fitted_standardizer(self):
        frames = [make_frame(37), make_frame(38), make_frame(39)]
        for f in frames:
            self.tokenizer.standardizer.fit(f.events, f.valid)
        self.tokenizer.standardizer.finalize()
        out = self.tokenizer(collate_frames(frames))
        self.assertEqual(out.shape, (3, N_TOKEN, HIDDEN))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        rms = out.square().mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), rtol=0.0, atol=1e-4)
        out.square().mean().backward()
        self.assertIsNotNone(self.tokenizer.tau.grad)
        self.assertTrue(torch.isfinite(self.tokenizer.tau.grad).all())


if __name__ == "__main__":
    unittest.main()
