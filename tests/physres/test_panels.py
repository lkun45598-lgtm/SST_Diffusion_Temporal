"""Exercise disk layout and paired targets on a small, entirely synthetic grid."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from physres.protocol import DEV
from physres.validation import (
    bands,
    context,
    daily,
    prepare,
    residual_fusion,
    trajectory_regimes,
)


class PanelTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.enterContext(patch.multiple(context, H=32, W=32, WORK=root / "work", ROOT=root))
        self.enterContext(patch.multiple(prepare, H=32, W=32, LON=context.LON[:32], ROOT=root))
        self.enterContext(patch.object(residual_fusion, "WORK", root / "work"))
        self.enterContext(patch.object(trajectory_regimes, "ROOT", root))
        context.WORK.mkdir()
        bands.masks.cache_clear()
        self.addCleanup(bands.masks.cache_clear)
        stats = dict(
            train_start="2019-01",
            train_end_exclusive="2023-07",
            starts=list(DEV),
            thresholds={str(h): dict(q10=-0.7, q90=0.7, median_abs=0.4) for h in (1, 3, 6, 12)},
        )
        context.save(root / "statistics.json", stats)
        np.save(root / "wet.npy", np.ones((32, 32), bool))
        d = root / "b0"
        d.mkdir()
        g = np.random.default_rng(321)
        x = g.normal(size=(192, 1024)).astype("f4")
        y = x.copy()
        y[1:, 16:] = np.nan
        support = np.zeros(np.isfinite(y).sum(), dtype=list(prepare.SUPPORT.items()))
        support["day"] = (np.where(np.isfinite(y))[0] + 8) // 24
        support["age"] = g.integers(1, 50, len(support))
        support["bits"] = 1
        support["deep"] = support["age"] > 12
        for key in ("heat", "wind", "dist", "tr", "grad"):
            support[key] = g.random(len(support))
        np.save(d / "support.npy", support)
        np.save(d / "truth.npy", y)
        np.save(d / "quality.npy", np.zeros_like(x, dtype="u1"))
        for k in ("M0", "mu", "sd"):
            np.save(d / (k + ".npy"), np.ones_like(x))
        for m in prepare.MEMBERS:
            np.save(d / (m + ".npy"), np.broadcast_to(x[:, :, None], (*x.shape, 8)))

    def test_support_and_residuals(self):
        counts = prepare.panel(0)
        self.assertEqual(counts["a32"], 1)
        self.assertEqual(counts["fr"], 30 * 30)
        self.assertEqual(counts["d6"], (192 - 6) * 16)
        self.assertGreater(counts["warm"], 0)
        for _, i, coef in daily.chunks(0, "warm"):
            np.testing.assert_allclose(coef.sum(1), 0, atol=1e-14)
            self.assertEqual(daily.proj(context.ar(0, "M1"), i, coef).shape, (len(i), 8))
        trajectory_regimes.classify(0)
        bands.compute((0, "M5a"))
        residual_fusion.calc((0, "M5a"))
        params = residual_fusion.fit("M5a", [0])
        np.testing.assert_allclose(np.asarray(params["J"]).sum(1), 1.0)
        self.assertEqual(params["n"], counts["y"])

    def test_visible_labels_rejected(self):
        np.save(self.root / "b0" / "quality.npy", np.full((192, 1024), 5, dtype="u1"))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            prepare.panel(0)
