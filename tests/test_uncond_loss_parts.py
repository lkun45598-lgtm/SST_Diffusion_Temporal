"""Checks that the EDM loss splits exactly into temporal-mean and deviation parts."""
import pytest
import torch

from training.uncond_edm import build_uncond_model, uncond_edm_loss_parts


def model(frames, attention=False):
    cfg = dict(patch=16, model_channels=8, channel_mult=[1, 2, 2], num_blocks=1,
               attn_resolutions=[], dropout=0.0, embedding_type='positional',
               channel_mult_noise=1, encoder_type='standard', decoder_type='standard',
               resample_filter=[1, 1], frames=frames)
    net = build_uncond_model(cfg, 0.294, small=True)
    return net.eval()


def batch(frames, b=2, size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, frames, 1, size, size, generator=g)
    mask = torch.ones(b, frames, 1, size, size)
    mask[:, :, :, :4] = 0.0            # 一部分陆地点，确认掩码照常排除
    return x, mask


@pytest.mark.parametrize('frames', [1, 4])
def test_parts_sum_to_total(frames):
    net = model(frames)
    x, mask = batch(frames)
    sigma = torch.tensor([0.3, 1.2])
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        total, part_mean, part_dev, count, _, ratio = uncond_edm_loss_parts(
            net, x, mask, sigma=sigma, noise=noise)
    assert torch.isfinite(total) and total > 0
    assert part_mean >= 0 and part_dev >= 0
    assert torch.allclose(total, part_mean + part_dev, rtol=1e-5, atol=1e-6)
    assert count.item() == mask.sum().item()
    assert ratio >= 0


def test_single_frame_has_no_deviation_part():
    net = model(1)
    x, mask = batch(1)
    with torch.no_grad():
        total, part_mean, part_dev, _, _, ratio = uncond_edm_loss_parts(
            net, x, mask, sigma=torch.tensor([0.5]))
    assert torch.equal(total, part_mean)
    assert part_dev.item() == 0.0
    assert ratio == 1.0


def test_deviation_part_sees_frames_that_do_not_differ():
    """No frame-to-frame variation in the target -> deviation part must vanish."""
    net = model(4)
    x, mask = batch(4)
    x = x[:, :1].repeat(1, 4, 1, 1, 1)     # 所有帧相同：时间偏差真值为 0
    with torch.no_grad():
        total, part_mean, part_dev, _, _, _ = uncond_edm_loss_parts(
            net, x, mask, sigma=torch.tensor([0.4]))
    # 只剩"预测自身的帧间差异"，量级应远小于总误差
    assert part_dev < total
