"""Training-only double-exponential spatial kernel and independent AR(1) components."""

import math

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.optimize import least_squares

from ..protocol import H, W

rs = [0, 1, 2, 4, 8, 16, 32, 64]
lags = [0, 1, 2, 3, 6, 12, 24]
N = 1280


def filt(ell):
    k2 = np.square(2 * np.pi * np.fft.fftfreq(N)[:, None]) + np.square(
        2 * np.pi * np.fft.rfftfreq(N)
    )
    f = (1 + ell**2 * k2) ** (-0.75)
    f /= np.sqrt(irfft2(f**2)[0, 0])
    cov = irfft2(f**2)
    assert abs(cov[0, 0] - 1) < 1e-12
    return f, cov


def fit(empirical, counts):
    """Fit the discrete two-component law from training-only correlation and pair counts."""
    emp, n = np.asarray(empirical, float), np.asarray(counts, float)
    if (
        emp.shape != (len(lags), len(rs))
        or emp.shape != n.shape
        or not np.isfinite(emp).all()
        or not np.isfinite(n).all()
        or np.any(n <= 0)
    ):
        raise ValueError("Expected finite 7 by 8 training correlations with positive counts")
    R = np.asarray(rs)
    T = np.asarray(lags)[:, None]

    def fitcorr(typ):
        import functools

        @functools.lru_cache(200)
        def axis(short_length):
            if typ == "gaussian":
                return np.exp(-0.5 * (R / short_length) ** 2)
            return filt(short_length)[1][0, R]

        def calc(z):
            w, short_length, long_length, a, b = z
            return w * a**T * axis(short_length) + (1 - w) * b**T * axis(long_length)

        def obj(z):
            return ((calc(z) - emp) * np.sqrt(n / n.max())).ravel()

        sol = least_squares(
            obj,
            [0.4, 2.0, 28.0, 0.4, 0.96],
            bounds=([0, 0.05, 5, 0, 0], [1, 25, 150, 0.9999, 0.9999]),
            max_nfev=60,
        )
        assert sol.success and sol.x[1] < sol.x[2]
        return dict(
            params=sol.x.tolist(),
            fitted=calc(sol.x).tolist(),
            residual=(calc(sol.x) - emp).tolist(),
            loss=float(2 * sol.cost),
        )

    e = fitcorr("exponential")
    g = fitcorr("gaussian")

    w, ls, ll, ps, pl = e["params"]
    fs, ks = filt(ls)
    fl, kl = filt(ll)
    eig = []
    for z in (ks, kl):
        i, j = np.indices((16, 16)).reshape(2, -1)
        eig.append(np.linalg.eigvalsh(z[i[:, None] - i, j[:, None] - j]).min())
    assert min(eig) >= 0

    return dict(
        exponential=e, gaussian=g, unit=[ks[0, 0], kl[0, 0]], min_eigen=eig, grid=N, r=rs, t=lags
    ), dict(fs=fs, fl=fl, ks=ks, kl=kl)


def simulate(parameters, filters, seed, shape=(H, W)):
    """Stream a stationary, standardized M2+ trajectory. Use independent seeds per member."""
    w, _, _, ps, pl = parameters
    rng = np.random.default_rng(seed)
    h, b = shape
    n = filters["fs"].shape[0]
    if h > n or b > n or min(shape) < 1:
        raise ValueError("Invalid crop")

    def innovation(f):
        return irfft2(f * rfft2(rng.standard_normal((n, n))), s=(n, n))[:h, :b].copy()

    s = long_state = None
    while True:
        us, ul = innovation(filters["fs"]), innovation(filters["fl"])
        if s is None:
            s, long_state = us, ul
        else:
            s, long_state = (
                ps * s + math.sqrt(1 - ps**2) * us,
                pl * long_state + math.sqrt(1 - pl**2) * ul,
            )
        yield math.sqrt(w) * s + math.sqrt(1 - w) * long_state
