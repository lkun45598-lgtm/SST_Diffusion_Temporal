"""CPU tests. No checkpoint, network, data files, or training loop."""

import unittest

import numpy as np
import torch

from physres.models import pixel, query, wavelet
from physres.models.conditioning import Grid, previous_observation
from physres.models.dit import PhysResDiT, project, roll, sample
from physres.models.gaussian import members
from physres.models.spatial import PhysSpatial, combine
from physres.protocol import H, W


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)

    def test_masked_moments(self):
        observations = torch.randn(len(query.AGES), 6, 7)
        visible = torch.rand_like(observations) > 0.4
        missing = observations.masked_fill(~visible, float("nan"))
        for fn, stop in [(pixel.native_stats, 12), (query.sufficient_statistics, 116)]:
            expected = fn(observations[:stop], visible[:stop])
            torch.testing.assert_close(fn(missing[:stop], visible[:stop]), expected)
        self.assertEqual(query.AGES[-1], 330)

    def test_causal_state_and_condition(self):
        wet = np.zeros((H, W), bool)
        wet[10, 15:17] = True
        y = np.array([[19.0, 20.0], [28.0, 30.0]], dtype="f4")
        q = np.array([[5, 0], [0, 4]], dtype="u1")
        mu = np.full_like(y, 17.0)
        code, state = previous_observation(y, q, mu, wet, 2)
        np.testing.assert_array_equal(code, [[0, 0], [1, 0]])
        np.testing.assert_array_equal(state[:, 0], [[0, 0], [1, 0]])
        grid = Grid(2, wet, np.zeros((5, H, W), "f4"), 1, wet, wet)
        args = [
            torch.as_tensor(a) for a in (y, q, code, state, np.stack([mu, np.ones_like(mu)], 1))
        ]
        args.extend([torch.zeros(2, 5), torch.ones(2, 13, 88, 120)])
        (c, met), _ = grid.condition(args, weather=False)
        args[0] = args[0].masked_fill(args[1] == 0, float("nan"))
        (other, _), _ = grid.condition(args)
        torch.testing.assert_close(c, other)
        self.assertEqual(c.shape, (1, 2, 12, H, W))
        self.assertFalse(met[:, :, :11].any())
        self.assertTrue(met[:, :, 11:].all())
        torch.testing.assert_close(c[0, :, 1, 10, 15:17], torch.tensor([[1.0, 0.0], [0.0, 0.5]]))

    def test_wavelet_roundtrip_and_energy(self):
        x = torch.randn(2, 3, 4, 16, 24)
        packets = wavelet.wpt2(x)
        torch.testing.assert_close(wavelet.iwpt2(packets), x)
        torch.testing.assert_close(packets.square().sum(), x.square().sum())

    @torch.inference_mode()
    def test_temporal_attention(self):
        block = wavelet.Block(16, 2, 2)
        # Exercise all three paths, including the initially closed time gate.
        block.mod.bias.fill_(0.5)
        x = torch.randn(1, 6, 3, 4, 16)
        c = torch.randn_like(x)
        first = block(x, c, None, None, 0)
        x[:, 4:] = torch.randn_like(x[:, 4:])
        c[:, 4:] = torch.randn_like(c[:, 4:])
        second = block(x, c, None, None, 0)
        torch.testing.assert_close(first[:, :4], second[:, :4])
        self.assertFalse(torch.equal(first[:, 4:], second[:, 4:]))

    @torch.inference_mode()
    def test_native_shapes(self):
        # Meta tensors check full resolution without dense attention allocations.
        spatial = PhysSpatial("B").to("meta")
        self.assertEqual(sum(t.numel() for t in spatial.parameters()), 514846)
        denoiser = PhysResDiT("M5a").to("meta")
        self.assertEqual(sum(t.numel() for t in denoiser.parameters()), 38283873)
        with torch.device("meta"):
            args = (
                torch.empty(1, 2, 116, 176, 240),
                torch.empty(1, 20, 176, 240),
                torch.empty(1, 3, 19),
                torch.empty(1, 3, pixel.SIZE),
                torch.empty(1, 3, query.CHANNELS * 7),
            )
            z = spatial(
                torch.ones(H, W, dtype=torch.bool), torch.zeros(3, 2, dtype=torch.long), args
            )
            self.assertEqual(z.shape, (1, 2, H, W))
            x = torch.empty(1, 6, H, W)
            condition = torch.empty(1, 6, 12, H, W), torch.empty(1, 6, 13, 88, 120)
            self.assertEqual(denoiser(x, torch.ones(1, 6), condition).shape, x.shape)

    def test_gaussian_sequence(self):
        frames = [(torch.zeros(7, 9), torch.ones(7, 9))] * 2
        independent = list(members(frames, 0))
        spatial = list(members(frames, 0, length=1.4, ar1=0.0))
        correlated = list(members(frames, 0, length=1.4, ar1=0.8))
        self.assertEqual(independent[0].shape, (8, 7, 9))
        torch.testing.assert_close(independent[0], next(members(frames, 0)))
        torch.testing.assert_close(correlated[0], spatial[0])
        torch.testing.assert_close(correlated[1], 0.8 * spatial[0] + 0.6 * spatial[1])

    def test_seed_variance(self):
        preds = [torch.tensor([[[[m]], [[2.0]]]]) for m in (1.0, 3.0)]
        mu, sd = combine(preds, torch.tensor(20.0), torch.tensor(True))
        self.assertEqual(mu.item(), 22.0)
        self.assertAlmostEqual(sd.square().item(), 5.0, places=5)

    def test_project_and_roll(self):
        w = torch.tensor([0.0, 0.5, 1.0])
        ones = torch.ones_like(w)
        for s, expected in ((0.35, [0.0, 0.0, 1.0]), (0.36, [0.0, 1.0, 1.0])):
            torch.testing.assert_close(
                project(ones * 0, s, ones, w, ones * 0), torch.tensor(expected)
            )
        c = torch.zeros(1, 6, 12, 2, 3)
        c[:, :, 0] = 7.0
        c[:, :, 1] = w
        c[:, :, 2, 0] = 1.0
        condition = (c, None)
        calls = []

        def clean(x, sigma, condition):
            calls.append(sigma.clone())
            return torch.zeros_like(x)

        x = sample(clean, condition, 1)
        self.assertEqual(len(calls), 47)
        self.assertTrue((x[:, :, 0, 2] == 7.0).all())
        self.assertFalse(x[:, :, 1].any())
        fields = list(roll(clean, [(condition, torch.zeros_like(x))] * 2, 1, 0, 0))
        self.assertEqual(torch.cat(fields, dim=1).shape, (1, 8, 2, 3))
        self.assertTrue((calls[-1][:, :2] == 0.005).all())
