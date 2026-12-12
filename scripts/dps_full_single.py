"""单帧无条件先验的整场 DPS：分块降噪 + 混合，用于和条件模型做配对对照。

与 dps_demo_single.py 的区别：那个只在 256 patch 上跑；这里用 TiledDenoiser 把整场
(951x701) 切成 256 patch、stride 混合，逐块调用同一个先验，得到整场后验。

用法:
    python scripts/dps_full_single.py --ckpt <单帧 ckpt> \
        --input <含 observed/valid/E 的 npz> --truth-llc <LLC 缓存时间> \
        --out outputs/reports/<dir> --steps 48 --guidance 20
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import grids
from training.uncond_edm import build_uncond_model
from training.uncond_posterior import TiledDenoiser, GaussianObservation
from scripts.dps_demo_single import dps_sample


def llc_truth(time_str):
    idx = json.load(open(ROOT / 'cache' / 'llc' / 'index.json'))
    hit = [k for k, e in enumerate(idx) if e['time'] == time_str]
    if not hit:
        raise SystemExit(f'LLC 缓存里没有 {time_str}')
    sst = np.memmap(ROOT / 'cache' / 'llc' / 'sst.dat', 'f4', 'r',
                    shape=(len(idx), *grids.SHAPE))
    return np.array(sst[hit[0]]).astype('f4')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--input', required=True, help='含 observed/valid/E 的 npz')
    p.add_argument('--truth-llc', default='', help='LLC 缓存时间戳，给了才计算 RMSE')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--stride', type=int, default=192)
    p.add_argument('--guidance', type=float, default=20.0)
    p.add_argument('--stop-sigma', type=float, default=0.2,
                   help='低于该 sigma 不再施加引导：末段引导实测几乎无效，省掉反传')
    p.add_argument('--no-bf16', action='store_true', help='关闭 bf16 autocast（默认开启）')
    p.add_argument('--obs-error-degc', type=float, default=0.3)
    p.add_argument('--max-rms-degc', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=419)
    p.add_argument('--device', default='cuda')
    p.add_argument('--clim', default='',
                   help='距平 ckpt 必须给：climatology_harmonics.npz，用于把绝对 °C 转成距平')
    p.add_argument('--clim-min-count', type=int, default=50,
                   help='气候态样本数门槛：低于此值的像素按陆地剔除。JAXA 岸线 256 个像素 10 年零观测，'
                        '原先 NaN 填 0 会在重建图上产生近 0°C 黑块')
    p.add_argument('--target-time', default='', help='取气候态的时间；缺省读 input 的 target_time')
    a = p.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['config']
    if cfg['frames'] != 1:
        raise SystemExit(f'需要单帧 checkpoint，得到 frames={cfg["frames"]}')
    net = build_uncond_model(cfg, ck['data_manifest']['norm']['sigma_data']).to(dev).eval()
    net.load_state_dict(ck['ema'], strict=True)
    for q in net.parameters():
        q.requires_grad_(False)
    tiled = TiledDenoiser(net, patch=cfg['patch'], stride=a.stride).to(dev)

    z = np.load(a.input)
    E_np = z['E'].astype(bool)
    obs_np = z['observed'][-1].astype('f4')           # 目标帧（最后一帧）
    val_np = z['valid'][-1].astype(bool)
    # 归一化必须取自 checkpoint，不能硬编码：原始 °C 口径 (mu≈26.63, scale≈3.08)
    # 与距平口径 (mu=0, scale=1) 混用会让输入偏出 ~8.6 个标准差（2026-12-11 那批 DPS 数字
    # 就是因此作废的）。有 npz 自带 norm 时优先用它。
    norm = ck['data_manifest']['norm']
    mu, scale = float(norm['mu']), float(norm['scale'])
    if 'norm' in z:
        zmu, zscale = float(z['norm'][0]), float(z['norm'][1])
        if not (np.isclose(zmu, mu) and np.isclose(zscale, scale)):
            raise SystemExit(f'输入 npz 的 norm ({zmu}, {zscale}) 与 ckpt 的 ({mu}, {scale}) 不一致')

    # 距平 ckpt（mu=0, scale=1）必须减掉 LLC 气候态，否则绝对场直接进模型会偏 ~27 °C
    C_np = np.zeros(grids.SHAPE, 'f4')
    clim_ok = np.ones(grids.SHAPE, bool)
    if a.clim:
        zc = np.load(a.clim)
        beta = zc['beta'].astype('f4')
        # LLC 的 beta 是 (5,701,951)，JAXA 的是 (701,951,5)；统一成末维系数
        if beta.shape[0] == 5:
            beta = np.transpose(beta[:5], (1, 2, 0))
        else:
            beta = beta[..., :5]
        tt = a.target_time or str(z['target_time'])
        t64 = np.datetime64(tt)
        doy = int((t64.astype('datetime64[D]')
                   - t64.astype('datetime64[Y]').astype('datetime64[D]')
                   ).astype('timedelta64[D]').astype('i8') + 1)
        from training.jaxa_anom_dataset import annual_basis
        C_np = np.tensordot(annual_basis(np.array([doy]))[0], beta,
                            axes=([0], [-1])).astype('f4')
        clim_ok = np.isfinite(C_np)
        # 样本不足的像素不是"缺一天"，而是 JAXA 在该点从来没给过有效反演（岸线像素，
        # 实测 256 个点 10 年全部 q=0）。填 0 会让输出变成 0 °C 黑块，所以直接把它们
        # 从海洋掩码里剔掉，当陆地处理，而不是编一个气候态。
        if 'count' in zc.files:
            cnt = zc['count']
            enough = cnt >= a.clim_min_count
            dropped = int((E_np & ~enough).sum())
            if dropped:
                print(f'[clim] {dropped} 个海洋像素样本 < {a.clim_min_count}，按陆地剔除', flush=True)
            E_np = E_np & enough
            clim_ok = clim_ok & enough
        C_np = np.where(clim_ok, C_np, 0.0)
        print(f'[clim] {tt} doy={doy} 有效像素 {clim_ok.mean()*100:.1f}%', flush=True)
    elif mu == 0.0 and scale == 1.0:
        raise SystemExit('ckpt 是距平口径，必须给 --clim（否则输入是绝对 °C，偏 ~27 sigma）')
    val_np = val_np & clim_ok

    E = torch.from_numpy(E_np).float()[None, None, None].to(dev)
    vals = torch.from_numpy(np.where(val_np, (obs_np - C_np - mu) / scale, 0.0)).float()[None, None, None].to(dev)
    mask = torch.from_numpy(val_np).float()[None, None, None].to(dev)
    std = a.obs_error_degc / scale
    # reduction='sum'：mean 会把真值 loss 除以有效像素数（全场约 2.6 万），
    # 梯度被稀释到 1e-5 量级，guidance 调到 200 也拉不动观测（实测改动仅 0.11 °C）。
    # sum 下梯度量级正常，由 clip_rms(max_rms) 控制每步最大修正。
    obs = GaussianObservation(values=vals, mask=mask, std=std, reduction='sum')

    amp = dict(enabled=not a.no_bf16 and dev.type == 'cuda')
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, **amp):
        prior = tiled(torch.randn_like(E) * tiled.sigma_max,
                      torch.tensor(tiled.sigma_max, device=dev), E)
    with torch.autocast(dev.type, dtype=torch.bfloat16, **amp):
        cur = dps_sample(tiled, E, obs, steps=a.steps, seed=a.seed, guidance=a.guidance,
                         max_rms=a.max_rms_degc / scale, stop_sigma=a.stop_sigma)

    cur_np = cur[0, 0, 0].cpu().numpy() * scale + mu + C_np
    prior_np = prior[0, 0, 0].cpu().numpy() * scale + mu + C_np
    hole = E_np & ~val_np

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'fields.npz', current=cur_np, prior=prior_np,
                        observed=obs_np, valid=val_np, E=E_np, lat=grids.LAT, lon=grids.LON)
    metrics = dict(steps=a.steps, stride=a.stride, guidance=a.guidance,
                   obs_error_degc=a.obs_error_degc, hole_px=int(hole.sum()),
                   tiles=tiled.last_diagnostics)
    if a.truth_llc:
        truth = llc_truth(a.truth_llc)
        r = lambda x, m: float(np.sqrt(((x - truth)[m] ** 2).mean()))
        metrics.update(rmse_hole=r(cur_np, hole), rmse_obs=r(cur_np, val_np),
                       rmse_prior_hole=r(prior_np, hole), truth_time=a.truth_llc)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
