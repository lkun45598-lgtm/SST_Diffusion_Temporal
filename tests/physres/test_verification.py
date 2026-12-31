"""Synthetic checks for verification support, probability scores and native extensions."""

import importlib
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri

from physres.protocol import DEV, END, check_hour, hr
from physres.validation import (
    bands,
    context,
    daily,
    fair_bridge,
    kernel,
    native,
    uqcore,
    uqfit,
)
from physres.validation.__main__ import STAGES, compile_helpers
from physres.validation.ecc_attribution import ranks
from physres.validation.structure_phase import phase


class VerificationTests(unittest.TestCase):
    def test_runner(self):
        for name in STAGES:
            self.assertTrue(callable(importlib.import_module("physres.validation." + name).run))

    def test_development_period(self):
        meta = dict(train_start="2019-01", train_end_exclusive="2023-07", starts=list(DEV))
        self.assertEqual(context.validate_time(meta), list(map(hr, DEV)))
        check_hour(END - 1)
        for bad in (END, hr("2023-09"), hr("2018-12")):
            with self.assertRaises(ValueError):
                check_hour(bad)
        for date in ("2024-03-26", "2024-02-01", "2024-03-01T16"):
            meta["starts"][-1] = date
            with self.assertRaises(ValueError):
                context.validate_time(meta)

    def test_paired_resampling_by_block(self):
        self.assertEqual(daily.B.shape, (4005, 36))
        np.testing.assert_array_equal(daily.B[5:].reshape(-1, 4, 9).sum(2), 9)
        data = {"pt/RMSE": np.stack((np.full(36, 9.0), np.ones(36)))}
        np.testing.assert_array_equal(daily.dist(data, "pt/RMSE"), 3.0)

    def test_scores_against_pairwise_distances(self):
        g = np.random.default_rng(968)
        x = g.normal(size=(12, 8))
        y = g.normal(size=12)
        error = np.abs(x - y[:, None]).mean(1)
        pairs = np.abs(x[:, :, None] - x[:, None, :]).sum((1, 2))
        empirical, fair = daily.emp(x, y)
        np.testing.assert_allclose(empirical, error - pairs / (2 * 8 * 8))
        np.testing.assert_allclose(fair, error - pairs / (2 * 8 * 7))
        with self.assertRaises(ValueError):
            daily.emp(x[:, :1], y)
        p = np.array([0.0, 0.25, 1.0])
        bs, corrected = daily.brier(p, np.array([0, 1, 1]))
        np.testing.assert_allclose(bs - corrected, p * (1 - p) / 7)

    def test_identical_ecc_marginals_with_ties(self):
        g = np.random.default_rng(82)
        raw = g.integers(0, 4, size=(25, 8))
        z = ranks(raw, g)
        np.testing.assert_array_equal(
            np.take_along_axis(raw, z.argsort(1), 1), np.sort(raw, axis=1)
        )
        pool = np.sort(g.normal(size=raw.shape), axis=1)
        mapped = np.take_along_axis(pool, z, axis=1)
        np.testing.assert_array_equal(np.sort(mapped, axis=1), pool)

    def test_bands_coast_and_anchors(self):
        wet = np.ones((22, 26), bool)
        wet[:10, :11] = False
        anchors = np.arange(wet.sum()) % 7 == 0
        with patch.object(bands, "wetmask", return_value=wet):
            bands.masks.cache_clear()
            self.addCleanup(bands.masks.cache_clear)
            flat = bands.decompose(np.ones(wet.sum()), np.zeros_like(anchors))
            np.testing.assert_allclose(flat[:, 0], 1.0)
            result = bands.decompose(np.ones(wet.sum()), anchors)
            np.testing.assert_array_equal(result[anchors], 0.0)
            np.testing.assert_allclose(result.sum(1), ~anchors)

    def test_random_phase(self):
        g = np.random.default_rng(72)
        x = g.normal(size=(2, 32, 32, 3))
        scrambled, error = phase(x, g)
        self.assertLess(error, 1e-10)
        self.assertFalse(np.allclose(x, scrambled))
        np.testing.assert_allclose(scrambled.mean((1, 2)), x.mean((1, 2)), atol=1e-12)

    def test_ar_sequence(self):
        filters = dict(fs=np.ones((12, 7)), fl=np.ones((12, 7)))

        def first(seed):
            it = kernel.simulate([0.25, 1.0, 2.0, 0.1, 0.8], filters, seed, (7, 6))
            return np.stack([next(it), next(it)])

        np.testing.assert_array_equal(first(3), first(3))
        self.assertFalse(np.allclose(first(3), first(4)))

    def test_u6m_matches_u7_and_zero_amplitude(self):
        g = np.random.default_rng(269)
        fields = {
            "sd": g.uniform(0.2, 1.0, 80),
            "mu": g.normal(size=80),
            "M5a": g.normal(size=(80, 8)),
            "B1M5a-4": g.normal(size=80),
        }
        params = dict(outer=0, train=[1, 2, 3], gamma=0.35, c=1.1)
        i = np.arange(80).reshape(-1, 2)

        def law(name):
            return uqcore.Law(0, "M5a", name).linear("d1", i, np.array([[-1.0, 1.0]]), None)

        with (
            patch.object(uqcore, "read", return_value=params),
            patch.object(uqcore, "ar", side_effect=lambda block, key: fields[key]),
            patch.object(daily, "ker", return_value=[(1.0, 0.7, np.ones((1, 1)))]),
        ):
            mu, offsets, noise = law("U7")
            ref, centers, s = law("U6m")
            self.assertIsNone(centers)
            np.testing.assert_allclose(mu, ref)
            np.testing.assert_allclose(noise**2 + offsets.var(1), s**2)
            params["gamma"] = 0
            mu, offsets, noise = law("U7")
            self.assertIsNone(offsets)
            np.testing.assert_allclose(noise, law("U2star")[2])

    def test_native_bad_dimensions(self):
        with self.assertRaises(ValueError):
            native.mixp(np.zeros((4, 33)), np.zeros(4), np.ones(4))
        with self.assertRaises(ValueError):
            native.exceed(np.ones((4, 7)), np.ones((4, 7)), np.ones(4), np.ones(4), 0.5)
        with self.assertRaises(ValueError):
            fair_bridge.fss(np.array([0, -1]), np.ones((2, 2)), [3], (3, 3))

    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "C++17 compiler not found")
    def test_compiled_scores(self):
        # Windows locks loaded libraries. Dispose of the subprocess before cleaning up.
        with TemporaryDirectory() as temp:
            work = Path(temp) / "work"
            work.mkdir()
            compile_helpers(work)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import runpy,sys; runpy.run_path(sys.argv[1])['check_native']()",
                    str(Path(__file__).resolve()),
                ],
                env=dict(os.environ, PHYSRES_RUN=temp),
                check=True,
            )


def check_native():
    e = np.array([-0.75, 0.5, 0.0])
    s = np.array([0.7, 1.0, 0.5])
    x = np.zeros((3, 8))
    z = native.mixp(x, e, s, flags=1)
    np.testing.assert_allclose(z[:, 0], daily.ncrps(e, s))
    np.testing.assert_allclose(z[:, 3], ndtr(-e / s))
    np.testing.assert_allclose(native.bounds(x, s), s[:, None] * ndtri([0.05, 0.1, 0.9, 0.95]))
    np.testing.assert_allclose(
        native.exceed(x, x, s, s, 0.85), np.exp(-0.5 * (0.85 / s) ** 2), atol=1e-11
    )
    cells = np.array([0, 1, 3, 4, 6, 8])
    truth = np.array([0, 1, 0, 1, 0, 1])
    f, _ = fair_bridge.fss(
        cells, np.column_stack((truth, truth, 1 - truth)), [1, 3], (3, 3), binary=True
    )
    np.testing.assert_allclose(f[0, :, 0], f[0, :, 1])
    np.testing.assert_allclose(f[1, 0], [0, 6])
    with (
        patch.object(uqfit, "corr", return_value=np.eye(100)),
        patch.object(uqfit, "info") as capture,
    ):
        uqfit.unit()
        assert capture.call_args.kwargs["mean_var_cov_max"] < 1e-10
