"""Eight independent M1 or space-time correlated M2 draws per hour."""

import math

import torch

from ..protocol import H, W


def ar_filter(length, device, shape=(H, W)):
    """Spatial Gaussian covariance on a padded grid. Length is in grid cells."""
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Expected a positive correlation length")
    margin = math.ceil(6 * length)
    h, w = (n + margin for n in shape)
    y = torch.fft.fftfreq(h, device=device, dtype=torch.float64) * h
    x = torch.fft.fftfreq(w, device=device, dtype=torch.float64) * w
    kernel = torch.exp(-0.5 * (x[None, :].square() + y[:, None].square()) / length**2)
    power = torch.fft.rfft2(kernel).real.clamp_min(0)
    norm = torch.fft.irfft2(power, s=(h, w))[0, 0]
    return (power / norm).sqrt().float(), (h, w)


def members(frames, block, *, length=None, ar1=None, seed=20261229):
    """Yield [8,H,W] draws from chronological pairs of dense M1 mean and SD.

    Call once per block. Omit both parameters for M1, set both for M2.
    Filtering precedes masking to avoid correlations across flattened coastlines.
    """
    if block not in range(4) or (length is None) != (ar1 is None):
        raise ValueError("Expected a development block and either zero or two M2 parameters")
    if ar1 is not None and not abs(ar1) < 1:
        raise ValueError("Expected a stationary AR(1) coefficient")
    generator = state = None
    for mean, sd in frames:
        if mean.ndim != 2 or mean.shape != sd.shape or mean.device != sd.device:
            raise ValueError("Expected two matching 2D fields")
        if generator is None:
            shape = mean.shape
            device = mean.device
            generator = torch.Generator(device=device).manual_seed(seed + 7000 + block)
            padded = shape
            if length is not None:
                filt, padded = ar_filter(length, device, shape)
        if mean.shape != shape or mean.device != device:
            raise ValueError("Grid and device must be constant within a block")
        eta = torch.randn(8, *padded, device=device, generator=generator, dtype=torch.float32)
        if length is not None:
            eta = torch.fft.irfft2(filt * torch.fft.rfft2(eta), s=padded)[:, : shape[0], : shape[1]]
            if state is not None:
                eta = ar1 * state + math.sqrt(1 - ar1**2) * eta
            state = eta
        yield mean.float() + sd.float() * eta
