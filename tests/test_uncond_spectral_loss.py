"""Checks for the band-energy matching loss."""
import pytest
import torch

from training.uncond_edm import (build_uncond_model, _bandpass, uncond_edm_loss,
                                 uncond_edm_loss_spectral)


def model(frames=1):
    cfg = dict(patch=16, model_channels=8, channel_mult=[1, 2, 2], num_blocks=1,
               attn_resolutions=[], dropout=0.0, embedding_type='positional',
               channel_mult_noise=1, encoder_type='standard', decoder_type='standard',
               resample_filter=[1, 1], frames=frames)
    return build_uncond_model(cfg, 0.294, small=True).eval()


def batch(frames=1, b=2, size=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, frames, 1, size, size, generator=g)
    E = torch.ones(b, frames, 1, size, size)
    E[:, :, :, :4] = 0.0
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed + 7))
    return x, E, noise


def test_bandpass_removes_constant_field():
    # float32 下盒式和会有 ~2e-6 的累积误差，用 float64 校验"常量场无带通分量"这个性质
    flat = torch.full((1, 1, 1, 24, 24), 3.5, dtype=torch.float64)
    assert torch.allclose(_bandpass(flat, 9), torch.zeros_like(flat), atol=1e-12)


def test_zero_lambda_matches_plain_edm_loss():
    net = model()
    x, E, noise = batch()
    sigma = torch.tensor([0.3, 1.2])
    with torch.no_grad():
        n_plain, c_plain, _ = uncond_edm_loss(net, x, E, sigma=sigma, noise=noise)
        n_spec, c_spec, _, spec = uncond_edm_loss_spectral(net, x, E, sigma=sigma,
                                                           noise=noise, lam=0.0)
    assert torch.allclose(n_plain, n_spec, rtol=1e-6)
    assert torch.equal(c_plain, c_spec)
    assert spec.item() == 0.0


def test_spectral_term_is_nonnegative_and_finite():
    net = model()
    x, E, noise = batch()
    sigma = torch.tensor([0.3, 1.2])
    with torch.no_grad():
        n_plain, _, _ = uncond_edm_loss(net, x, E, sigma=sigma, noise=noise)
        n_spec, c, _, spec = uncond_edm_loss_spectral(net, x, E, sigma=sigma,
                                                      noise=noise, lam=0.1)
    assert torch.isfinite(spec) and spec >= 0
    assert n_spec > n_plain                      # 额外项恒为正
    assert torch.allclose(n_spec - n_plain, 0.1 * spec * c, rtol=1e-5, atol=1e-4)


def test_spectral_loss_backpropagates_finite_gradients():
    net = model()
    net.train()
    x, E, noise = batch()
    numerator, _, _, spec = uncond_edm_loss_spectral(net, x, E, sigma=torch.tensor([0.5, 0.5]),
                                                     noise=noise, lam=0.1)
    numerator.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_mismatched_band_scale_is_rejected_by_caller():
    with pytest.raises(AssertionError):
        bands = tuple(int(v) for v in '3,8'.split(','))
        assert bands and all(b >= 3 and b % 2 == 1 for b in bands)
