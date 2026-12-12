"""单帧无条件先验的 DPS 演示：抽 1% 观测像素，比较引导前后的重建与真值。

24 帧版的 posterior_heun_sample 把帧数写死为 24（E.shape[1:3]!=(24,1) 直接拒绝），
这里按同样的数学（EDM Heun + 通过去噪器的观测似然梯度）实现单帧版本，观测项直接复用
training.uncond_posterior.GaussianObservation，避免两套似然定义。
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import grids, plotstyle
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model
from training.uncond_posterior import GaussianObservation


def clip_rms(g, limit):
    """只裁剪引导修正本身的 RMS，先验漂移不受影响。"""
    rms = g.square().mean().sqrt()
    return g * (limit / rms.clamp_min(1e-12)) if float(rms) > limit else g


def dps_sample(net, E, obs, *, steps=48, rho=7.0, seed=0, guidance=1.0, max_rms=0.25,
               stop_sigma=0.0):
    if net.training:
        raise ValueError('need net.eval()')
    gen = torch.Generator(device=E.device).manual_seed(seed)
    sched = torch.linspace(0, 1, steps, device=E.device, dtype=torch.float64)
    sched = (net.sigma_max ** (1 / rho) + sched * (net.sigma_min ** (1 / rho) - net.sigma_max ** (1 / rho))) ** rho
    sched = torch.cat([sched, sched.new_zeros(1)]).float()
    x = torch.randn(E.shape, device=E.device, generator=gen) * sched[0] * E

    obs_list = [] if obs is None else (list(obs) if isinstance(obs, (list, tuple)) else [obs])

    def denoise(state, sigma):
        # 引导退火：只在 sigma > stop_sigma 时施加观测约束。低 sigma 阶段放开，
        # 让先验自己合成细尺度纹理，否则似然会把所有像素拉向"满足稀疏观测"的平滑解。
        active = obs_list and float(sigma) > stop_sigma
        with torch.enable_grad():
            leaf = (state * E).detach().requires_grad_(True)
            clean = net(leaf, sigma, E)
            if active:
                # 多个观测（稀疏 JAXA + 稠密 MUR）各自按有效像素数平均后相加，
                # weight 负责平衡两者，避免稠密项在梯度里压倒稀疏项。
                loss = sum(o.loss(clean, E) for o in obs_list).sum()
            else:
                loss = None
            grad = torch.autograd.grad(loss, leaf)[0] if loss is not None else torch.zeros_like(leaf)
        return clean.detach(), clip_rms(grad, max_rms)

    for cur, nxt in zip(sched[:-1], sched[1:]):
        clean, grad = denoise(x, cur)
        drift = (x - clean) / cur + float(cur) * guidance * grad
        euler = (x + (nxt - cur) * drift) * E
        if nxt > 0:
            clean2, grad2 = denoise(euler, nxt)
            drift2 = (euler - clean2) / nxt + float(nxt) * guidance * grad2
            x = (x + (nxt - cur) * (drift + drift2) / 2) * E
        else:
            x = euler
        if not torch.isfinite(x).all():
            raise FloatingPointError('nonfinite sampler state')
    return x


def rmse(a, b, mask):
    d = (a - b)[mask]
    return float(np.sqrt(np.square(d).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--sample', type=int, default=0)
    p.add_argument('--frac', type=float, default=0.01, help='观测像素占海洋像素比例')
    p.add_argument('--obs-std', type=float, default=0.1, help='观测误差（归一化单位）')
    p.add_argument('--steps', type=int, default=48)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--guidance', type=float, default=1.0)
    p.add_argument('--stop-sigma', type=float, default=0.0,
                   help='sigma 降到该值以下就停止引导，把细尺度交还给先验（0 表示全程引导）')
    p.add_argument('--mur-obs', action='store_true',
                   help='把当日 MUR 作为稠密观测加入似然（同化式），而不是当初始化；'
                        '它只提供量级约束，纹理仍由先验生成')
    p.add_argument('--mur-std', type=float, default=0.24,
                   help='MUR 观测误差（归一化单位）。实测 MUR 对 LLC 的 RMSE 0.74°C / scale 3.08 ≈ 0.24')
    p.add_argument('--mur-weight', type=float, default=1.0,
                   help='MUR 似然项权重，用于和稀疏 JAXA 项平衡')
    p.add_argument('--mur-block', type=int, default=8,
                   help='MUR 项按 block×block 块均值比较。1=逐像素（会把 MUR 的平滑性学进来），'
                        '8/16 只约束粗尺度，纹理仍由先验生成')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['config']
    assert cfg['frames'] == 1, 'this demo is single-frame only'
    ds = LLCUnconditionalDataset(a.manifest, split='val', length=10000, seed=419, frames=1)
    net = build_uncond_model(cfg, ck['data_manifest']['norm']['sigma_data']).to(dev).eval()
    net.load_state_dict(ck['ema'], strict=True)
    scale = ds.scale

    b = ds[a.sample]
    x0 = b['x'][None].to(dev).float()            # [1,1,1,H,W] 归一化真值
    E = b['E'][None].to(dev).float()
    ocean = (E[0, 0, 0] > 0.5).cpu().numpy()

    # 抽 1% 海洋像素作为观测，加观测误差
    idx = np.flatnonzero(ocean)
    rng = np.random.default_rng(2000 + a.sample)
    pick = rng.choice(idx, size=max(1, int(round(a.frac * idx.size))), replace=False)
    mask_np = np.zeros_like(ocean)
    mask_np.flat[pick] = True
    obs_mask = torch.from_numpy(mask_np)[None, None, None].to(dev).float()
    noise = torch.randn(x0.shape, generator=torch.Generator(device=dev).manual_seed(3000 + a.sample), device=dev)
    obs_values = torch.where(obs_mask.bool(), x0 + a.obs_std * noise * E, torch.zeros_like(x0))

    obs = GaussianObservation(values=obs_values, mask=obs_mask, std=a.obs_std)

    # 同化式的 MUR 项：稠密但有误差（RMSE≈0.74°C）。它约束量级和低波数，
    # 观测误差 0.24（归一化）远大于 1% JAXA 的 0.1，所以不会抢走细尺度。
    obs_list = [obs]
    mur_np = None
    if a.mur_obs:
        mur_idx = json.load(open(ROOT / 'cache' / 'mur' / 'index.json'))
        day = str(b['time_start'])[:10]
        hit = [k for k, e in enumerate(mur_idx) if e['time'][:10] == day]
        if not hit:
            raise SystemExit(f'MUR 缓存里没有 {day} 的数据')
        y0, x0p = map(int, b['patch_yx'])
        h, w = ocean.shape
        sst = np.memmap(ROOT / 'cache' / 'mur' / 'sst.dat', 'f4', 'r',
                        shape=(len(mur_idx), *grids.SHAPE))
        mur_np = np.array(sst[hit[0]][y0:y0 + h, x0p:x0p + w]).astype('f8')
        mur_mask_np = ocean & np.isfinite(mur_np)
        mur_vals = torch.from_numpy(np.where(mur_mask_np, (np.nan_to_num(mur_np, nan=ds.mu) - ds.mu) / scale, 0.0)
                                    ).float()[None, None, None].to(dev)
        mur_mask = torch.from_numpy(mur_mask_np).float()[None, None, None].to(dev)
        obs_list.append(GaussianObservation(values=mur_vals, mask=mur_mask, std=a.mur_std,
                                            weight=a.mur_weight, name='mur', block=a.mur_block))
        print(f'MUR 同化项 {day}: {int(mur_mask_np.sum())} 像素, std {a.mur_std}, '
              f'weight {a.mur_weight}, block {a.mur_block}', flush=True)

    with torch.no_grad():
        prior = dps_sample(net, E, None, steps=a.steps, seed=a.seed)
    dps = dps_sample(net, E, obs_list, steps=a.steps, seed=a.seed, guidance=a.guidance,
                     max_rms=0.25, stop_sigma=a.stop_sigma)

    prior_np = prior[0, 0, 0].cpu().numpy() * scale + ds.mu
    dps_np = dps[0, 0, 0].cpu().numpy() * scale + ds.mu
    truth_np = x0[0, 0, 0].cpu().numpy() * scale + ds.mu
    obs_show = np.where(mask_np, truth_np, np.nan)
    unseen = ocean & ~mask_np

    metrics = dict(
        sample=a.sample, frac=a.frac, obs_std=a.obs_std, steps=a.steps, guidance=a.guidance,
        n_obs=int(mask_np.sum()), n_unseen=int(unseen.sum()),
        rmse_prior_unseen=rmse(prior_np, truth_np, unseen),
        rmse_dps_unseen=rmse(dps_np, truth_np, unseen),
        rmse_prior_obs=rmse(prior_np, truth_np, mask_np),
        rmse_dps_obs=rmse(dps_np, truth_np, mask_np),
        prior_std=float(prior_np[ocean].std()), dps_std=float(dps_np[ocean].std()),
        truth_std=float(truth_np[ocean].std()),
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'fields.npz', truth=truth_np, prior=prior_np, dps=dps_np,
                        obs_mask=mask_np, ocean=ocean, lat=b['patch_yx'].numpy())
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)

    # 出图：真值 / 1% 观测 / 无引导采样 / DPS 重建
    y, x = map(int, b['patch_yx'])
    h, w = truth_np.shape
    extent = (float(grids.LON[x]), float(grids.LON[x + w - 1]),
              float(grids.LAT[y + h - 1]), float(grids.LAT[y]))
    land = ~ocean
    vmin = float(np.floor(min(truth_np[ocean].min(), dps_np[ocean].min()) * 2) / 2)
    vmax = float(np.ceil(max(truth_np[ocean].max(), dps_np[ocean].max()) * 2) / 2)
    cmap = plotstyle.sst_cmap()
    plotstyle.apply_paper_style(small=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), constrained_layout=True)
    panels = [(truth_np, 'LLC truth'), (obs_show, f'1% observations ({metrics["n_obs"]} px)'),
              (prior_np, f'prior only  RMSE {metrics["rmse_prior_unseen"]:.2f} °C'),
              (dps_np, f'DPS  RMSE {metrics["rmse_dps_unseen"]:.2f} °C')]
    im = None
    for ax_, (field, label) in zip(axes, panels):
        plotstyle.gray_base(ax_, land, extent=extent)
        im = plotstyle.draw(ax_, field, land, cmap, vmin, vmax, extent=extent)
        plotstyle.title(ax_, label)
        ax_.set_xticks([]); ax_.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8, label='SST (°C)')
    path = plotstyle.fig_path(out.name, 'dps_demo', f'single_case{a.sample}')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plotstyle.save_fig(fig, path)
    print('figure', path, flush=True)


if __name__ == '__main__':
    main()
