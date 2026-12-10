#!/usr/bin/env bash
# 远端自检：单帧数据集 + 模型前向。只在 CPU 上跑，不占 GPU。
set -euo pipefail
cd /home/lz/SST_Diffusion_Temperol
CUDA_VISIBLE_DEVICES='' /home/lz/miniconda3/envs/pytorch/bin/python - <<'PY'
import torch, yaml
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model
m='outputs/reports/20261210_uncond24/data_24x1h_remote/manifest.json'
ds=LLCUnconditionalDataset(m,length=4,frames=1)
b=ds[0]
print('dataset OK', tuple(b['x'].shape), tuple(b['E'].shape),
      'finite', bool(torch.isfinite(b['x']).all()))
cfg=yaml.safe_load(open('configs/model/uncond_edm_multiscale_calibrated_single.yaml'))
net=build_uncond_model(cfg,0.294).eval()
x=b['x'][None]; E=b['E'][None]
with torch.no_grad():
    y=net(x,torch.tensor([0.3]),E)
print('forward OK', tuple(y.shape), 'finite', bool(torch.isfinite(y).all()))
print('REMOTE_CHECK_DONE')
PY
