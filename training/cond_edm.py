"""条件 EDM Baseline：在 EDM 预条件外包一层"条件拼输入"的包装。

约束（docs/edm_reuse.md B.1、implementation_plan.md §4）：
  - EDM 的 c_skip / c_out / c_in / c_noise 公式一个字不改，且只作用于 X_sigma；
  - 条件通道（y·V、V、E）只拼在送入网络的输入上，不进预条件；
  - 网络输出单通道干净场；loss 权重沿用 EDMLoss 的 λ(σ)。

上游 EDMPrecond 强制 in_channels == out_channels，无法直接用于 1+3 → 1，所以这里
用同样的公式包 SongUNet，不复制 EDM 的其它部分。
"""
import importlib.util, os, sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDM = os.path.join(ROOT, "vendor", "edm")
if EDM not in sys.path:                      # 只为 torch_utils 提供导入路径
    sys.path.insert(0, EDM)


def _load_edm_networks():
    """按文件路径加载 EDM 的 networks.py。

    本项目有自己的 `training` 包，与 EDM 的 `training/` 同名，不能用 `from training.networks`。
    """
    spec = importlib.util.spec_from_file_location(
        "edm_networks", os.path.join(EDM, "training", "networks.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["edm_networks"] = mod
    spec.loader.exec_module(mod)
    return mod


SongUNet = _load_edm_networks().SongUNet
from .global_branch import GlobalCoarseNet, sample_to_patch   # noqa: E402


def residual_base(net, Gx, pos, patch):
    """残差参数化的基线 c：冻结的全局粗场网络输出，双线性采样到 patch，已 detach。

    x = c + r。c 只由观测（Gx）决定，不含目标帧云下真值；训练和推理必须用同一个 c。
    """
    coarse = net.coarse_net(Gx)
    return sample_to_patch(coarse, pos.float(), patch).detach()


def attach_coarse(net, frames=12, gin_shape=(88, 120), share_features=False):
    """早期融合版：挂全局粗场网络。build_model 时 cond_channels 须已包含背景通道（2T+1+1）。"""
    net.coarse_net = GlobalCoarseNet(frames=frames, gin_shape=gin_shape)
    if share_features:
        block = net.model.dec['32x32_in0']
        net.context_projection = nn.Conv2d(net.coarse_net.out.in_channels, block.out_channels, 1)
        nn.init.zeros_(net.context_projection.weight)
        nn.init.zeros_(net.context_projection.bias)
        def add_context(module, inputs, output):
            features, position = net._context
            local_context = sample_to_patch(features, position.float(), output.shape[-1])
            return output + net.context_projection(local_context).to(output.dtype)
        block.register_forward_hook(add_context)
    return sum(p.numel() for p in net.coarse_net.parameters())


class CondEDMPrecond(nn.Module):
    """D(x; σ, cond) = c_skip·x + c_out·F([c_in·x, cond], c_noise)。"""

    def __init__(self, img_resolution=256, img_channels=1, cond_channels=3,
                 sigma_min=0.002, sigma_max=80.0, sigma_data=0.81,
                 **model_kwargs):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.cond_channels = cond_channels
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = SongUNet(img_resolution=img_resolution,
                              in_channels=img_channels + cond_channels,
                              out_channels=img_channels, label_dim=0, **model_kwargs)

    def forward(self, x, sigma, cond, frames=1, Gx=None, pos=None):
        """frames>1 时 x/cond 的形状是 (B·T, ·, H, W)，时间维由 TemporalAdapter 自己还原。

        Gx (B,T,3,gy,gx) / pos (B,4)：全局分支输入与 patch 位置（挂了 global_branch 时必须给）。
        未挂全局分支时两者必须为 None，行为与之前逐位一致。
        """
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        ctx = getattr(self, "temporal_ctx", None)
        if ctx is not None:
            assert x.shape[0] % frames == 0, f"batch {x.shape[0]} 不能被 frames={frames} 整除"
            ctx.set(x.shape[0] // frames, frames)
        cnet = getattr(self, "coarse_net", None)
        if cnet is not None:                    # 早期融合：全局粗场 → 背景条件通道
            assert Gx is not None and pos is not None, "挂了 coarse_net，必须传 Gx 与 pos"
            if hasattr(self, "context_projection"):
                coarse, features = cnet(Gx, return_features=True)
                self._context = features, pos
            else:
                coarse = cnet(Gx)                                    # (B,1,gy,gx)
            self.last_coarse = coarse                            # 供训练的辅助 loss 读取
            bg_src = coarse.detach() if getattr(self, "detach_base", False) else coarse
            bg = sample_to_patch(bg_src, pos.to(torch.float32), x.shape[-1])
            cond = torch.cat([cond, bg.to(cond.dtype)], dim=1)
        gctx = getattr(self, "global_ctx", None)
        if gctx is not None:
            assert Gx is not None and pos is not None, "挂了全局分支，必须传 Gx 与 pos"
            B = x.shape[0] // frames
            assert Gx.shape[0] == B and Gx.shape[1] == frames, \
                f"Gx {tuple(Gx.shape)} 与 B={B}, T={frames} 不符"
            g = self.global_branch(Gx)
            gctx.set(g["tokens"], g["cov"], pos.to(torch.float32), B, frames)
        elif cnet is None:
            assert Gx is None and pos is None, "未挂全局分支却传了 Gx/pos"
        sd = self.sigma_data
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sd ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        inp = torch.cat([c_in * x, cond], dim=1)
        try:
            F_x = self.model(inp, c_noise.flatten(), class_labels=None)
        finally:
            if hasattr(self, "context_projection"):
                self._context = None
            if gctx is not None:
                gctx.clear()                    # 不让上一次的 token 残留到下一次前向
        return c_skip * x + c_out * F_x.to(torch.float32)


def edm_loss(net, x, cond, region, P_mean=-1.2, P_std=1.2, sigma_data=None, frames=1,
             Gx=None, pos=None, grad_weight=0.0, grad_lags=(1, 2)):
    """EDM 加权 MSE，只在 region=1 的位置计损。返回 (loss, sigma)。

    weight 公式与 vendor/edm/training/loss.py::EDMLoss 完全相同。
    x 形状 (B·T, C, H, W)：一个视频的 T 帧共用同一个 σ（同一段信号、同一噪声等级），
    所以 σ 按 B 采样后沿时间维复制。

    grad_weight>0 时额外加一项有限差分梯度匹配（同一 weight、同一 region）：
        L_grad = weight · mean( (ΔD − Δx)² )，Δ 取 (h, v) 两个方向、lag∈grad_lags 的中心差。
    目的是直接惩罚「去噪估计的局部梯度比真值平」——MSE 本身在数学上偏向平滑解
    （见 docs/SESSION_HANDOFF_20261209_PM.md §1.7）。不改变主损失的定义与权重。
    """
    sd = getattr(net, "module", net).sigma_data if sigma_data is None else sigma_data   # DDP 不代理自定义属性
    B = x.shape[0] // frames
    rnd = torch.randn([B, 1, 1, 1], device=x.device)
    sigma = (rnd * P_std + P_mean).exp().repeat_interleave(frames, dim=0)
    weight = (sigma ** 2 + sd ** 2) / (sigma * sd) ** 2
    n = torch.randn_like(x) * sigma
    D = net(x + n, sigma, cond, frames=frames, **({} if Gx is None else dict(Gx=Gx, pos=pos)))
    err = ((D - x) ** 2) * region
    denom = region.sum().clamp(min=1.0)
    loss = (weight * err).sum() / denom
    if grad_weight > 0:
        g_num, g_den = 0.0, region.new_zeros(())
        for lag in grad_lags:
            if x.shape[-1] <= lag or x.shape[-2] <= lag:
                continue
            for axis in (-1, -2):
                sl_a = [slice(None)] * x.ndim
                sl_b = [slice(None)] * x.ndim
                sl_a[axis] = slice(0, x.shape[axis] - lag)
                sl_b[axis] = slice(lag, x.shape[axis])
                da, db = D[tuple(sl_a)], D[tuple(sl_b)]
                xa, xb = x[tuple(sl_a)], x[tuple(sl_b)]
                ra, rb = region[tuple(sl_a)], region[tuple(sl_b)]
                m = ra * rb
                d = ((db - da) - (xb - xa)) ** 2 * m
                g_num = g_num + (weight * d).sum()
                g_den = g_den + m.sum()
        loss = loss + grad_weight * g_num / g_den.clamp(min=1.0)
    return loss, sigma


@torch.no_grad()
def heun_sample(net, cond, shape, steps=32, sigma_min=None, sigma_max=None, rho=7.0,
                seed=0, init=None, x_clamp=None, reinject=False, resample=1, frames=1,
                Gx=None, pos=None, obs_ch=(0, 1), reinject_base=None):
    """Heun 采样（EDM generate.py 的确定性版本，公式未改），条件每步复用。

    两个可选开关，默认全关，此时与 EDM 原版逐位一致：
      reinject=True（G1）：每步把观测区 V 换成 y + σ·ε —— 与训练时喂给网络的加噪状态同分布
        （edm_loss 里就是全图加噪），只改观测区，云洞区保留生成结果。
      resample>1（G2，需 G1）：RePaint 式跳跃重采样，每个噪声级走 resample 遍；遍与遍之间
        把状态从 σ_next 加噪回到 σ_cur（噪声量 sqrt(σ_cur²-σ_next²)，EDM 边际分布的精确值），
        重新钉观测后再走一遍。计算量正比于 resample。
    """
    assert resample == 1 or reinject, "resample>1 (G2) 需要 reinject (G1)"
    dev = cond.device
    sigma_min = net.sigma_min if sigma_min is None else sigma_min
    sigma_max = net.sigma_max if sigma_max is None else sigma_max
    # seed 可为列表：batch 维均分成 len(seed) 块，每块独立 generator（K 路并行采样与串行逐位一致）
    gens = [torch.Generator(device=dev).manual_seed(int(s_))
            for s_ in (seed if isinstance(seed, (list, tuple)) else [seed])]

    def _randn(shp):
        n = shp[0] // len(gens)
        return torch.cat([torch.randn((n, *shp[1:]), generator=gg, device=dev) for gg in gens])

    x = _randn(shape) * sigma_max if init is None else init
    step_i = torch.arange(steps, dtype=torch.float64)
    t_steps = (sigma_max ** (1 / rho) + step_i / (steps - 1) *
               (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])]).to(dev).float()

    if reinject:
        # cond = cat([x·V, V, E])：前两通道就是归一化观测与观测掩码
        # obs_ch = (观测值通道, 观测掩码通道)；早期融合时是第 T 帧的 (T-1, 2T-1)
        y_obs, V = cond[:, obs_ch[0]:obs_ch[0] + 1], cond[:, obs_ch[1]:obs_ch[1] + 1]
        if reinject_base is not None:      # 残差模式：状态是 r，观测须换成 y - c
            y_obs = y_obs - reinject_base

        def _reinj(z, sig):
            return z * (1 - V) + (y_obs + sig * _randn(z.shape)) * V

        x = _reinj(x, t_steps[0])

    gkw = {} if Gx is None else dict(Gx=Gx, pos=pos)
    for i in range(len(t_steps) - 1):
        t_cur, t_next = t_steps[i], t_steps[i + 1]
        for u in range(resample):
            denoised = net(x, t_cur.expand(shape[0]), cond, frames=frames, **gkw)
            d_cur = (x - denoised) / t_cur
            x_next = x + (t_next - t_cur) * d_cur
            if t_next > 0:
                denoised = net(x_next, t_next.expand(shape[0]), cond, frames=frames, **gkw)
                d_prime = (x_next - denoised) / t_next
                x_next = x + (t_next - t_cur) * 0.5 * (d_cur + d_prime)
            x_next = x_next.clamp(*x_clamp) if x_clamp else x_next
            x = _reinj(x_next, t_next) if reinject else x_next
            if u < resample - 1 and t_next > 0:          # G2：回跳到 σ_cur 再来一遍
                x = x + (t_cur ** 2 - t_next ** 2).sqrt() * _randn(x.shape)
                if reinject:
                    x = _reinj(x, t_cur)
    return x


def build_model(cfg_path=None, img_resolution=256, **over):
    """从 configs/model/baseline.yaml 建模型；over 可覆盖任意字段（Check 用小模型）。"""
    import yaml
    cfg = yaml.safe_load(open(cfg_path or os.path.join(ROOT, "configs", "model", "baseline.yaml")))
    cfg.update(over)
    net = CondEDMPrecond(
        img_resolution=img_resolution,
        img_channels=cfg.get("img_channels", 1),
        cond_channels=cfg.get("cond_channels", 3),
        sigma_min=cfg["sigma_min"], sigma_max=cfg["sigma_max"], sigma_data=cfg["sigma_data"],
        model_channels=cfg["model_channels"], channel_mult=cfg["channel_mult"],
        num_blocks=cfg["num_blocks"], attn_resolutions=cfg["attn_resolutions"],
        dropout=cfg["dropout"], embedding_type=cfg["embedding_type"],
        channel_mult_noise=cfg["channel_mult_noise"], encoder_type=cfg["encoder_type"],
        decoder_type=cfg["decoder_type"], resample_filter=cfg["resample_filter"],
    )
    return net, cfg
