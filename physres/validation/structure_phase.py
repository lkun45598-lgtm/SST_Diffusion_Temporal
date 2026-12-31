"""Conjugate-symmetric phase controls, tapered cross-spectra and absolute threshold FSS."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal.windows import tukey

from .context import RESULTS, W, ar, info, runpool, table
from .daily import B, ci, dist, group, load, met, records, store, threshold
from .fair_bridge import scales


def phase(z, g):
    f = np.fft.rfft2(z, axes=(1, 2))
    h = np.fft.rfft2(g.normal(size=z.shape), axes=(1, 2))
    h /= np.abs(h)
    h[:, 0, 0] = 1
    out = np.fft.irfft2(f * h, s=(32, 32), axes=(1, 2))
    err = np.max(np.abs(np.abs(np.fft.rfft2(out, axes=(1, 2))) - np.abs(f)))
    assert err < 1e-10
    return out, err


def calculate(b):
    tau = threshold()
    i = ar(b, "a32")
    n = len(i)
    ft = ar(b, "flat")[i[:, 0]]

    def get(k):
        return ar(b, k)[i].astype(float).reshape(n, 32, 32, -1)

    d = group(b)["day"][i[:, 0]]
    truth = get("y")
    mu = get("mu")
    f = np.fft.fftfreq(24)
    dy = 2.2239
    dx = dy * np.cos(np.deg2rad(29 - 0.02 * (ft // W + 15.5)))
    freq = np.hypot(f[None, :, None] / dy, f[None, None, :] / dx[:, None, None])
    win = np.outer(tukey(24, 0.3), tukey(24, 0.3))[None, :, :, None]

    def fft(z):
        q = z[:, 4:-4, 4:-4]
        return np.fft.fft2(win * (q - q.mean((1, 2), keepdims=True)), axes=(1, 2))

    def grad(z):
        return np.stack(
            (
                (z[:, 4:-4, 5:-3] - z[:, 4:-4, 3:-5]) / (2 * dx[:, None, None, None]),
                (z[:, 5:-3, 4:-4] - z[:, 3:-5, 4:-4]) / (2 * dy),
            ),
            -1,
        )

    ref = fft(truth)
    ag = grad(truth)
    gg = np.linalg.norm(ag, axis=-1)
    sel = gg >= np.quantile(gg, 0.85, axis=(1, 2), keepdims=True)

    def stripe(z):
        # Suspect scan-period peak in either orientation relative to its two neighbouring lines, independent of method.
        p = (
            np.abs(
                np.fft.fft2(
                    (z - z.mean((1, 2), keepdims=True))
                    * np.outer(np.hanning(32), np.hanning(32))[None, :, :, None],
                    axes=(1, 2),
                )
            )
            ** 2
        )
        ratios = []
        for ax in (1, 2):
            q = p.sum(axis=ax)[:, :, 0]
            for j in (4, 8, 16):
                ratios.append(q[:, j] * 2 / (q[:, j - 1] + q[:, j + 1] + 1e-20))
        return np.max(ratios, axis=0)

    strength = stripe(truth)
    valid = strength <= 3
    stress = np.ones(n, bool)
    stress[np.argsort(strength)[-int(np.ceil(n * 0.05)) :]] = False
    raw = records()
    masks = {
        tag: (freq >= lo) & (freq < hi)
        for tag, lo, hi in [
            ("gt32", 1e-15, 1 / 32),
            ("16-32", 1 / 32, 1 / 16),
            ("10-16", 1 / 16, 0.1),
            ("4.5-10", 0.1, 1 / 4.5),
        ]
    }

    def summary(tag, z):
        u = fft(z)
        pg = grad(z)
        g = np.linalg.norm(pg, axis=-1)
        daily = {}
        for band, take in masks.items():
            for k, v in [
                ("x", (u * ref.conj()).real),
                ("p", np.abs(u) ** 2),
                ("q", np.abs(ref) ** 2),
            ]:
                daily[band + "/" + k] = (v.mean(-1) * take).sum((1, 2))
        cos = (ag * pg).sum(-1) / np.maximum(g * gg, 1e-20)
        daily["cos"] = ((cos * sel).sum((1, 2, 3)) / sel.sum((1, 2, 3))) / g.shape[-1]
        for w in scales:

            def frac(z):
                return uniform_filter(
                    (z >= tau).astype(float), size=(1, w, w, 1), mode="constant"
                ) / uniform_filter(np.ones((1, 24, 24, 1)), size=(1, w, w, 1), mode="constant")

            p, q = frac(g), frac(gg)
            daily[f"FSS{w}/u"] = (2 * p * q).mean((1, 2, 3))
            daily[f"FSS{w}/v"] = (p * p + q * q).mean((1, 2, 3))
        for lab, keep in [("full", np.ones(n, bool)), ("noStripe", valid), ("stress95", stress)]:
            met(raw, tag + "/" + lab, d[keep], **{k: v[keep] for k, v in daily.items()})

    summary("M1", mu)
    errs = []
    for m in ["M2+", "M5a", "M5b"]:
        z = get(m)
        summary(m, z)
        if m != "M2+":
            summary(m + "-mean", z.mean(3, keepdims=True))
            zz, e = phase(z - mu, np.random.default_rng([53454, b]))
            errs.append(e)
            summary(m + "-RandPhase", mu + zz)
    store("A3", b, raw)
    print(b, valid.sum(), n, max(errs))
    return dict(
        n=n, valid=int(valid.sum()), stress=int(stress.sum()), max_fft_error=float(max(errs))
    )


def finish():
    d = load("A3")
    rows = []
    names = ["M1", "M2+", "M5a", "M5b", "M5a-mean", "M5b-mean", "M5a-RandPhase", "M5b-RandPhase"]
    for sample in ["full", "noStripe", "stress95"]:
        out = {}
        for m in names:
            p = m + "/" + sample + "/"

            def total(k):
                return B @ d[p + k][0]

            scores = {"cos": dist(d, p + "cos")}
            for band in ["gt32", "16-32", "10-16", "4.5-10"]:
                scores[band] = total(band + "/x") ** 2 / (total(band + "/p") * total(band + "/q"))
            for w in scales:
                scores[f"FSS{w}"] = total(f"FSS{w}/u") / total(f"FSS{w}/v")
            out[m] = scores
        for m, z in out.items():
            for k, v in z.items():
                ref = m[:3] + "-RandPhase" if m.startswith("M5") and "Rand" not in m else "M1"
                rows.append(
                    dict(
                        sample=sample,
                        model=m,
                        metric=k,
                        reference=ref,
                        **ci(v),
                        **{"delta_" + key: q for key, q in ci(v - out[ref][k]).items()},
                    )
                )
    table(RESULTS / "A3_phase_coherence.csv", rows)


def run():
    checks = runpool(calculate, range(4), 4)
    assert all(v["n"] > 0 for v in checks)
    finish()
    info(
        "structure_phase",
        passed=True,
        blocks=checks,
        definition="pooled squared modulus cross-spectrum over paired sums; no DC, inner24 Tukey 0.3; per-patch strongest 15%; absolute threshold FSS; stripe filter truth-only Hann peak >3x neighbour at 4,8,16; also discard strongest 5 percent per block",
    )
