"""Weather inputs, conditioning tensors, and a separate supervision path."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from ..protocol import H, W, doy
from .query import geometry
from .wavelet import pad8


def basis(utc):
    t = np.asarray(utc, "datetime64[D]")
    y = t.astype("datetime64[Y]")
    day = (t - y.astype("datetime64[D]")).astype(float)
    period = ((y + 1).astype("datetime64[D]") - y.astype("datetime64[D]")).astype(float)
    a = day * (2 * np.pi / period)
    return np.stack([np.ones_like(a), np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)], axis=-1)


def thermal(hours, h, yx, geo, bright=None):
    assert len(hours) == 48 and hours.shape[1:] == (4, 65, 85)
    y, x = yx.float().unbind(1)
    xy = torch.stack([(4 + 0.08 * x) / 42 - 1, (4 + 0.08 * y) / 32 - 1], 1)
    raw = torch.cat([hours[:6, :2].flatten(0, 1), hours[:1, 3], hours[:, 2]])
    z = F.grid_sample(raw[None], xy[None, None], mode="bilinear", align_corners=True)[0, :, 0]
    u, v = z[:12].view(6, 2, -1).unbind(1)
    vel = torch.hypot(u, v)
    lw = z[12]
    sw = z[13:].view(2, 24, -1).clamp_min(0)
    local = (h % 24 + (104.0 + 0.02 * x) / 15) % 24
    lag = torch.arange(24, device=x.device)[:, None]
    duration = (local - lag).clamp(0, 1)
    today = sw[0]
    if bright is not None:
        # A fixed 80% clear-sky floor at the specified drifter sites only.
        # Yesterday and yesterday's cumulative flux remain factual.
        lat = torch.deg2rad(29.0 - 0.02 * y[bright])
        decl = 0.4091 * np.sin((doy(h) - 79.0) * 2.0 * np.pi / 365.25)
        alt = (
            lat.sin() * np.sin(decl)
            + lat.cos() * np.cos(decl) * ((local[bright] - lag - 12.0) * np.pi / 12.0).cos()
        )
        floor = 1361 * 0.8 * alt.clamp_min(0)
        today = today.clone()
        on_day = duration[:, bright] > 0
        today[:, bright] = torch.where(
            on_day, torch.maximum(today[:, bright], floor), today[:, bright]
        )
    cum = (duration * today).sum(0)
    prev = (duration * sw[1]).sum(0)
    tau = torch.where(
        geo[:, 6] > 0, (today[0] / (1361 * geo[:, 7]).clamp_min(30)).clamp(0, 1.2), 0.0
    )
    return torch.stack(
        [
            u[0] / 10,
            v[0] / 10,
            vel[0] / 12,
            vel.mean(0) / 12,
            vel.amin(0) / 12,
            today[0] / 800,
            lw / 400,
            cum / 5000,
            (today[0] - today[3]) / 500,
            tau,
            (cum - prev) / 3000,
        ],
        1,
    )


def weather_tokens(hours, h):
    """Return [H*W,8] geometry, [H*W,11] forcing and [13,88,120] DiT tokens.

    hours starts with the current ERA5 hour and ends 47 hours in the past.
    """
    from ..protocol import check_hour

    check_hour(h)
    y, x = torch.meshgrid(
        torch.arange(H, device=hours.device), torch.arange(W, device=hours.device), indexing="ij"
    )
    xy = torch.stack((y.ravel(), x.ravel()), 1)
    geom = geometry(xy, h % 24, doy(h))
    forcing = thermal(hours, h, xy, geom)
    lst = (h % 24 + (104 + 0.02 * xy[:, 1].float()) / 15) * np.pi / 12
    token = torch.cat([forcing, lst.sin()[:, None], lst.cos()[:, None]], 1)
    return geom, forcing, F.avg_pool2d(pad8(token.T.reshape(1, -1, H, W)), 8)[0]


def previous_observation(raw, quality, mean, wet, scale):
    """Encode previous observations of wet cells before updating the causal state.

    Inputs [T,Nwet]. Quality is 0, 4, or 5 after the artificial donor mask.
    Returns uint8 age codes and float16 [T,2,Nwet] residual and distance.
    """
    if (
        raw.shape != quality.shape
        or raw.shape != mean.shape
        or wet.shape != (H, W)
        or raw.shape[1] != wet.sum()
        or scale <= 0
    ):
        raise ValueError("Inconsistent observation, grid or scale")
    if not np.isin(quality, [0, 4, 5]).all() or wet.dtype != np.bool_:
        raise ValueError("Use a boolean wet mask and quality codes 0, 4, 5")
    code = np.empty(raw.shape, "u1")
    state = np.empty((len(raw), 2, raw.shape[1]), "f2")
    age = np.zeros(raw.shape[1], "u1")
    lag = np.zeros_like(age, "f4")
    full = np.zeros_like(wet)
    for i, q in enumerate(quality):
        v = q > 0
        code[i] = age
        state[i, 0] = lag
        full[wet] = v
        dist = distance_transform_edt(~full)[wet] if v.any() else np.hypot(H, W)
        state[i, 1] = np.log1p(dist) / 7
        expire = (age == 72) | (age == 144)
        age[(age > 0) & ~expire] += 1
        age[expire] = 0
        lag[expire] = 0
        age[v] = np.where(q[v] == 5, 1, 73)
        lag[v] = (raw[i, v] - mean[i, v]) / scale
    return code, state


def gradient(mu, e):
    # Centered differences on wet points. One-sided at the shoreline. Never cross land.
    terms = []
    for axis in (-1, -2):
        o = (1, 1, 0, 0) if axis == -1 else (0, 0, 1, 1)

        def side(x):
            a = F.pad(x, o)
            return a.narrow(axis, 0, x.size(axis)), a.narrow(axis, 2, x.size(axis))

        left, right = side(mu)
        left_wet, r = side(e.float())
        terms.append(((right - mu) * r + (mu - left) * left_wet) / (left_wet + r).clamp_min(1))
    return torch.hypot(*terms) * e


class Grid:
    """Convert wet-cell vectors to native fields. No project-specific I/O."""

    def __init__(self, scale, ocean, coefficients, clim_scale, depth, distance, device="cpu"):
        ocean = np.asarray(ocean, dtype=bool)
        if (
            ocean.shape != (H, W)
            or coefficients.shape != (5, H, W)
            or scale <= 0
            or clim_scale <= 0
        ):
            raise ValueError(
                "Expected native ocean grid, five climate coefficients and positive scales"
            )
        self.device = device
        self.scale = float(scale)
        self.clim_scale = float(clim_scale)
        self.wet = torch.as_tensor(ocean, device=device)
        self.idx = torch.as_tensor(np.flatnonzero(ocean), device=device)
        self.coef = torch.as_tensor(coefficients, device=device, dtype=torch.float32).flatten(1)
        g = np.stack(
            [np.log1p(np.where(ocean, depth, 0)) / 9, np.log1p(np.where(ocean, distance, 0)) / 6.1]
        )
        self.geo = torch.as_tensor(g, device=device, dtype=torch.float32)

    def dense(self, a):
        return a.new_zeros(*a.shape[:-1], H * W).index_copy_(-1, self.idx, a).unflatten(-1, (H, W))

    def condition(self, args, *, weather=True):
        y, q, code, st, b, phi, met = [x.to(self.device, non_blocking=True) for x in args]
        if not weather:
            met = met.clone()
            met[:, :11] = 0
        mu, sd = self.dense(b.float()).unbind(1)
        wet = self.wet.expand_as(mu)
        clim = (phi @ self.coef).reshape(-1, H, W)
        v = q > 0
        w = self.dense(((q == 5).float() + 0.5 * (q == 4).float()))
        yres = self.dense(torch.where(v, (y - b[:, 0].float()) / self.scale, 0.0))
        age = torch.where(code > 72, code - 72, code).float()
        conf = (0.97**age) * torch.where(code > 72, 0.5, 1.0) * (age > 0)
        age = torch.where(code == 0, 1.0, age / 72)
        last, dist = st.float().unbind(1)
        stat = self.dense(torch.stack([last, conf, age, dist], 1))
        cond = torch.cat(
            [
                torch.stack(
                    [
                        yres,
                        w,
                        wet,
                        ((mu - clim) / self.clim_scale) * wet,
                        gradient(mu, wet),
                        sd / self.scale,
                    ],
                    dim=1,
                ),
                stat,
                self.geo.expand(len(mu), -1, -1, -1),
            ],
            dim=1,
        )
        return (cond[None], met[None].float()), mu[None]

    def target(self, label, mu):
        a = label.to(self.device, non_blocking=True)
        good = torch.isfinite(a)
        hidden = self.dense(good)[None]
        truth = self.dense(torch.where(good, a, 0.0))[None]
        return hidden, torch.where(hidden, (truth - mu) / self.scale, 0.0)

    def training_inputs(self, batch, em=None, *, weather=True):
        args, label = batch
        cond, mu = self.condition(args, weather=weather)
        hidden, r = self.target(label, mu)
        y, w = cond[0][:, :, :2].unbind(2)
        x = torch.where(hidden, r, y)
        if em is not None:
            u = self.wet & ~hidden & (w == 0)
            x = torch.where(u, self.dense(em.to(self.device, non_blocking=True).float())[None], x)
        return cond, hidden, r, x
