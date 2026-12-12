"""Full-field EDM on the fixed ocean subspace, with shared temporal adapters."""
import torch
from torch import nn
from torch.nn import functional as F

from .cond_edm import SongUNet
from .temporal import attach_temporal


class UncondEDMPrecond(nn.Module):
    """整场扩散骨干。

    doy=True 时把 day-of-year 的 sin/cos 作为两个空间常数通道拼进输入。选常数通道而不是
    label 嵌入，是因为 label_dim 只接受标量，sin/cos 两维塞不进去；而 day-of-year 的
    关键正是年界处 365→1 的不连续，必须用 sin/cos 表达。
    """

    def __init__(self, sigma_data, img_resolution=256, sigma_min=0.002, sigma_max=80.0,
                 doy=False, **model_kwargs):
        super().__init__()
        if sigma_data is None or sigma_data <= 0:
            raise ValueError('A positive measured sigma_data is required')
        if not (0 < sigma_min < sigma_max):
            raise ValueError('Need 0 < sigma_min < sigma_max')
        self.sigma_data = float(sigma_data)
        self.sigma_min, self.sigma_max = float(sigma_min), float(sigma_max)
        self.use_doy = bool(doy)
        self.multiple = 2 ** (len(model_kwargs['channel_mult']) - 1)
        self.model = SongUNet(img_resolution=img_resolution,
                              in_channels=2 + (2 if self.use_doy else 0),
                              out_channels=1, label_dim=0, **model_kwargs)

    def forward(self, x, sigma, E, frames=None, doy=None):
        frames = x.shape[1] if frames is None else frames
        if x.ndim != 5 or x.shape[1:3] != (frames,1) or E.shape != x.shape:
            raise ValueError('Expected matching [B,T,1,H,W] SST and domain tensors')
        b,t = x.shape[:2]
        sigma = torch.as_tensor(sigma,device=x.device,dtype=torch.float32).reshape(-1)
        if sigma.numel() == 1:
            sigma = sigma.expand(b)
        if sigma.numel() != b or not torch.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError('Provide one positive finite sigma per sequence')
        self.temporal_ctx.set(b,t)
        sigma = sigma.repeat_interleave(t).reshape(-1,1,1,1)
        x = x.flatten(0,1).float() * E.flatten(0,1)
        mask = E.flatten(0,1).float()
        sd = self.sigma_data
        denominator = (sigma.square()+sd**2).sqrt()
        c_skip = sd**2 / denominator.square()
        c_out = sigma*sd / denominator
        inp = torch.cat([x/denominator,mask], dim=1)
        if self.use_doy:
            if doy is None:
                raise ValueError('doy conditioning is enabled but doy was not provided')
            d = torch.as_tensor(doy,device=x.device,dtype=torch.float32).reshape(-1)
            if d.numel()==1:
                d = d.expand(b)
            if d.numel()!=b:
                raise ValueError('Provide one day-of-year per sequence')
            ang = d.repeat_interleave(t)*(6.283185307179586/365.25)
            ch = torch.stack([ang.sin(),ang.cos()],dim=1)[:,:,None,None]
            inp = torch.cat([inp,ch.expand(-1,-1,inp.shape[-2],inp.shape[-1])],dim=1)
        h,w = inp.shape[-2:]
        ph,pw = (-h)%self.multiple, (-w)%self.multiple
        if ph or pw:
            inp = F.pad(inp,(0,pw,0,ph))
        prediction = self.model(inp, sigma.log().flatten()/4, class_labels=None).float()
        if ph or pw:
            prediction = prediction[...,:h,:w]
        return ((c_skip*x+c_out*prediction)*mask).reshape(b,t,1,*x.shape[-2:])


def build_uncond_model(cfg, sigma_data, small=False):
    options = {k:cfg[k] for k in ('model_channels','channel_mult','num_blocks','attn_resolutions',
                                  'dropout','embedding_type','channel_mult_noise','encoder_type',
                                  'decoder_type','resample_filter')}
    resolution = cfg['patch']
    # 整场（patch=704）时块名是 176x176/88x88，默认的 32x32 不存在，必须由配置指定。
    levels = tuple(cfg.get('temporal_levels', ('32x32',)))
    if small:
        resolution = 16
        options.update(model_channels=16,channel_mult=[1,2],num_blocks=1,attn_resolutions=[],dropout=0)
        levels = ('8x8',)
    net = UncondEDMPrecond(sigma_data, img_resolution=resolution,
                           sigma_min=cfg.get('sigma_min', 0.002),
                           sigma_max=cfg.get('sigma_max', 80.0),
                           doy=cfg.get('doy', False), **options)
    if cfg.get('temporal', {}).get('kind') == 'multiscale':
        from .spatiotemporal import attach_spatiotemporal
        temporal = cfg['temporal']
        conv_levels = ('16x16','8x8') if small else tuple(temporal['levels'])
        attention_levels = ('8x8',) if small else tuple(temporal['attention_levels'])
        attach_spatiotemporal(net,conv_levels,attention_levels)
    else:
        attach_temporal(net, levels=levels, causal=False)
    return net


def uncond_edm_loss(net, x, E, P_mean=-1.2, P_std=1.2, sigma=None, noise=None, doy=None,
                    valid=None):
    """Return weighted SUM and count, so accumulation/DDP normalize globally.

    valid: 可选的损失掩码（与 x 同形）。E 仍是网络的海洋掩码输入；真实观测只有部分像素
    有真值（JAXA 晴空），此时用 valid 替代 E 参与损失与计数，云下像素不产生梯度。
    """
    b = x.shape[0]
    if sigma is None:
        sigma = (torch.randn(b,device=x.device)*P_std+P_mean).exp()
    if noise is None:
        noise = torch.randn_like(x)
    s = sigma.reshape(b,1,1,1,1)
    raw = getattr(net,'module',net)
    sd = raw.sigma_data
    if getattr(raw,'use_doy',False) and doy is None:
        raise ValueError('This model takes day-of-year conditioning; pass doy=')
    prediction = net(x+s*noise*E,sigma,E,doy=doy) if getattr(raw,'use_doy',False) else net(x+s*noise*E,sigma,E)
    weight = (s.square()+sd**2)/(s*sd).square()
    w = E if valid is None else valid
    numerator = (weight*(prediction-x).square()*w).sum()
    return numerator, w.sum(), sigma


def _bandpass(a, k):
    """盒式低通的残差，近似 k 像素尺度的带通分量（replicate 填充避免边缘伪影）。"""
    shape = a.shape                                  # [..., H, W]，可能是 [B,T,1,H,W]
    flat = a.reshape(-1, 1, *shape[-2:])
    kernel = torch.ones(1, 1, k, k, device=a.device, dtype=a.dtype) / (k * k)
    padded = torch.nn.functional.pad(flat, (k // 2,) * 4, mode='replicate')
    low = torch.nn.functional.conv2d(padded, kernel)
    return (flat - low).reshape(shape)


def uncond_edm_loss_spectral(net, x, E, P_mean=-1.2, P_std=1.2, sigma=None, noise=None,
                             lam=0.1, bands=(3, 9, 21)):
    """EDM 损失 + 各尺度能量匹配项。

    诊断发现采样场的谱形与真值偏差明显（高频能量约 3 倍）。像素 L2 对谱形没有任何
    约束，这里额外惩罚"预测与真值在各带通尺度上的能量比"偏离 1：
        L_spec = mean_k ( log mean(band_k(pred)^2) - log mean(band_k(x)^2) )^2
    只约束能量、不约束相位，相位仍由 EDM 项负责。返回值与 uncond_edm_loss 同构，
    都是"加权和 + 计数"，方便累加/DPP 归一化。
    """
    b = x.shape[0]
    if sigma is None:
        sigma = (torch.randn(b, device=x.device) * P_std + P_mean).exp()
    if noise is None:
        noise = torch.randn_like(x)
    sigma = torch.as_tensor(sigma, device=x.device, dtype=torch.float32).reshape(-1)
    if sigma.numel() == 1:
        sigma = sigma.expand(b)
    s = sigma.reshape(b, 1, 1, 1, 1)
    raw = getattr(net, 'module', net)
    sd = raw.sigma_data
    prediction = net(x + s * noise * E, sigma, E)
    weight = (s.square() + sd**2) / (s * sd).square()
    numerator = (weight * (prediction - x).square() * E).sum()
    count = E.sum()
    spec = prediction.new_zeros(())
    if lam > 0:
        pred_m = prediction * E
        true_m = x * E
        for k in bands:
            ep = (_bandpass(pred_m, k).square() * E).sum() / count.clamp_min(1)
            et = (_bandpass(true_m, k).square() * E).sum() / count.clamp_min(1)
            spec = spec + (torch.log(ep + 1e-8) - torch.log(et + 1e-8)).square()
        spec = spec / len(bands)
        numerator = numerator + lam * spec * count
    return numerator, count, sigma, spec


def uncond_edm_loss_parts(net, x, E, sigma, noise=None, doy=None):
    """EDM loss split into temporal-mean and temporal-deviation parts.

    Both parts are weighted sums over ocean pixels, so they normalise exactly
    like ``uncond_edm_loss`` and satisfy ``total == mean + dev`` (the two
    errors are orthogonal because the deviation term sums to zero over time at
    every pixel and the mask is shared across frames).  With a single frame the
    deviation part is identically zero and everything lands in ``mean``.
    """
    b, t = x.shape[:2]
    if noise is None:
        noise = torch.randn_like(x)
    # 与 UncondEDMPrecond.forward 一致：标量 sigma 广播到整批。
    sigma = torch.as_tensor(sigma,device=x.device,dtype=torch.float32).reshape(-1)
    if sigma.numel() == 1:
        sigma = sigma.expand(b)
    s = sigma.reshape(b,1,1,1,1)
    raw = getattr(net,'module',net)
    sd = raw.sigma_data
    prediction = (net(x+s*noise*E,sigma,E,doy=doy) if getattr(raw,'use_doy',False)
                  else net(x+s*noise*E,sigma,E))
    weight = (s.square()+sd**2)/(s*sd).square()
    err = prediction-x
    total = (weight*err.square()*E).sum()
    if t <= 1:
        return total, total, err.new_zeros(()), E.sum(), sigma, 1.0
    err_mean = prediction.mean(dim=1,keepdim=True)-x.mean(dim=1,keepdim=True)
    err_dev = err-err_mean
    part_mean = (weight*err_mean.square()*E).sum()
    part_dev = (weight*err_dev.square()*E).sum()
    # 时间变率比：预测的帧间 std / 真值的帧间 std。接近 0 说明时序分支塌缩成
    # "所有帧输出同一张图"，接近 1 说明时间变率量级对（相位仍需频谱另行判断）。
    target_std = x.std(dim=1,unbiased=False).clamp_min(1e-8)
    tvar_ratio = float((prediction.std(dim=1,unbiased=False)/target_std).mean())
    return total, part_mean, part_dev, E.sum(), sigma, tvar_ratio


@torch.no_grad()
def uncond_heun_sample(net,E,steps=32,seed=0,rho=7.0):
    if steps < 2:
        raise ValueError('Heun needs at least two noise levels')
    generator = torch.Generator(device=E.device).manual_seed(seed)
    schedule = torch.linspace(0,1,steps,device=E.device,dtype=torch.float64)
    schedule = (net.sigma_max**(1/rho)+schedule*(net.sigma_min**(1/rho)-net.sigma_max**(1/rho)))**rho
    schedule = torch.cat([schedule, schedule.new_zeros(1)]).float()
    x = torch.randn(E.shape,device=E.device,generator=generator)*schedule[0]*E
    for cur,nxt in zip(schedule[:-1],schedule[1:]):
        denoised = net(x,cur,E)
        d = (x-denoised)/cur
        euler = (x+(nxt-cur)*d)*E
        if nxt > 0:
            d2 = (euler-net(euler,nxt,E))/nxt
            x = (x+(nxt-cur)*(d+d2)/2)*E
        else:
            x = euler
        if not torch.isfinite(x).all():
            raise FloatingPointError('Nonfinite sampler state')
    return x
