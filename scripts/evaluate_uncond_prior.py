"""Save generated EMA sequences and matched-domain spatial/temporal diagnostics."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model, uncond_heun_sample


def statistics(x,E,stride_hours=2):
    a=x[:,0].astype('f8')
    e=E[0,0].astype(bool)
    values=a[:,e]
    out=dict(mean=float(values.mean()),std=float(values.std()),
             quantiles=np.quantile(values,[.01,.05,.5,.95,.99]).tolist())
    for hours in (stride_hours,6,12):
        lag=hours//stride_hours
        delta=values[lag:]-values[:-lag]
        out[f'delta_{hours}h_rms']=float(np.sqrt(np.square(delta).mean()))
        left,right=values[:-lag].ravel(),values[lag:].ravel()
        out[f'correlation_{hours}h']=float(np.corrcoef(left,right)[0,1])
    gradient=[]
    for axis in (1,2):
        edges=e[1:,:]&e[:-1,:] if axis==1 else e[:,1:]&e[:,:-1]
        gradient.append(np.diff(a,axis=axis)[:,edges].ravel())
    out['gradient_rms_degC_per_pixel']=float(np.sqrt(np.square(np.concatenate(gradient)).mean()))
    # Hann-windowed, per-frame demeaned spectrum, weighted by the ocean mask.
    # 之前只在 e.all()（整个 patch 全海洋）时才算，而 patch 含陆地时几乎永不成立，
    # 高频诊断因此长期缺失。这里对任何海洋 patch 都算，并用 mask 能量归一化。
    window=np.outer(np.hanning(a.shape[-2]),np.hanning(a.shape[-1]))
    support=window*e[None]
    field=(a-a.mean((-2,-1),keepdims=True))*support
    spectrum=np.square(np.abs(np.fft.rfft2(field))).mean(0)
    spectrum/=max(float((support**2).mean()),1e-6)
    fy=np.fft.fftfreq(a.shape[-2])[:,None]
    fx=np.fft.rfftfreq(a.shape[-1])[None,:]
    r=np.sqrt(fx*fx+fy*fy)
    out['psd_energy_cycles_per_pixel']=[float(spectrum[(r>=lo)&(r<hi)].sum()) for lo,hi in ((0,.0625),(.0625,.25),(.25,.71))]
    return out


def denoise_rmse(net,x,E,sigmas,scale,seed=0):
    """固定 sigma 下的去噪 RMSE（°C），并给出"完全不去噪"的对照值 sigma*scale。

    无条件先验不能拿"生成样本 vs 某个真值 patch"算 RMSE（两者本就不该相等）；
    但给定 x0+sigma*noise，模型还原 x0 的误差是有确切意义的，也能直接换算成 °C。
    """
    noise=torch.randn(x.shape,generator=torch.Generator(device=x.device).manual_seed(seed),device=x.device)
    out={}
    for s in sigmas:
        sigma=torch.full((x.shape[0],),float(s),device=x.device)
        with torch.no_grad():
            pred=net(x+float(s)*noise*E,sigma,E)
        err=(pred-x)*E
        rmse=float(torch.sqrt(err.square().sum()/E.sum()))*scale
        out[f'sigma_{s:g}']=dict(rmse_degC=rmse,identity_degC=float(s)*scale)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ckpt',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--device',default='cuda',help='训练占满 GPU 时可用 cpu 做小样本诊断')
    p.add_argument('--threads',type=int,default=2,help='CPU 评估时的 torch 线程数（本机 256 核，2 线程太慢）')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    dev=torch.device(a.device)
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    cfg=ck['config']
    # 必须按 checkpoint 的 frames 取样本：不传会默认取 manifest 的 24 帧，
    # 单帧先验就会被当成 24 帧模型跑，采样慢 24 倍且诊断无意义。
    ds=LLCUnconditionalDataset(a.manifest,split='val',length=10000,seed=419,frames=cfg['frames'])
    # 训练时用 --sigma-data 覆盖 norm.sigma_data 后才写进 checkpoint，而数据集读的是
    # 磁盘上的原始 manifest（旧值 1.0）。比较前先按 checkpoint 的值对齐，否则永远不相等。
    stored=ck['data_manifest']['norm']['sigma_data']
    want=dict(ds.manifest['norm'],sigma_data=stored)
    assert ck['data_manifest']['norm']==want, f'归一化不一致: ckpt {ck["data_manifest"]["norm"]} vs manifest {want}'
    if ck['data_manifest'].get('cache')!=ds.manifest.get('cache'):
        print(f'注意: ckpt 与 manifest 的缓存路径不同（{ck["data_manifest"].get("cache")} vs '
              f'{ds.manifest.get("cache")}），只校验归一化与形状',flush=True)
    assert list(ck['data_manifest'].get('shape',[]))==list(ds.manifest.get('shape',[])), '网格形状不一致'
    net=build_uncond_model(cfg,stored).to(dev).eval()
    net.load_state_dict(ck['ema'],strict=True)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for i in range(a.n):
        b=ds[i]
        with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            generated=uncond_heun_sample(net,b['E'][None].to(dev),steps=a.steps,seed=1000+i)[0].cpu().numpy()
        mask=b['E'].numpy()
        real=np.where(mask,b['x'].numpy()*ds.scale+ds.mu,0)
        generated=np.where(mask,generated*ds.scale+ds.mu,0)
        np.savez_compressed(out/f'sequence_{i}.npz',real=real,generated=generated,E=mask,
                            time_start=b['time_start'],time_end=b['time_end'],patch_yx=b['patch_yx'].numpy())
        shuffled=real[np.random.default_rng(100+i).permutation(ds.frames)]
        x0=torch.from_numpy(np.ascontiguousarray(b['x'].numpy()[None])).to(dev).float()
        E0=torch.from_numpy(np.ascontiguousarray(b['E'].numpy()[None])).to(dev).float()
        denoise=denoise_rmse(net,x0,E0,(0.05,0.15,0.45,1.5),ds.scale,seed=200+i)
        results.append(dict(sample=i,time_start=b['time_start'],time_end=b['time_end'],
                            real=statistics(real,mask,ds.stride),generated=statistics(generated,mask,ds.stride),
                            static=statistics(np.repeat(real[:1],ds.frames,axis=0),mask,ds.stride),
                            shuffled=statistics(shuffled,mask,ds.stride),denoise=denoise))
        (out/'metrics.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(results[-1]),flush=True)


if __name__=='__main__':
    main()
