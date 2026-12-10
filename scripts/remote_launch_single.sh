#!/usr/bin/env bash
# 远端启动：24 帧校准版的单帧预热阶段（GPU 4-7）。
set -euo pipefail
cd /home/lz/SST_Diffusion_Temperol
mkdir -p outputs/reports outputs/experiments
CUDA_VISIBLE_DEVICES=4,5,6,7 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/lz/miniconda3/envs/pytorch/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_uncond.py \
  --config configs/model/uncond_edm_multiscale_calibrated_single.yaml \
  --manifest outputs/reports/20261210_uncond24/data_24x1h_remote/manifest.json \
  --out outputs/experiments/20261210_llc_uncond_single_calibrated \
  --frames 1 --steps 3000 --batch 1 --accum 3 --workers 0 --bf16 --grad-ckpt \
  --save-every 50 --val-every 250 --sigma-data 0.294 --clip-grad 10 \
  --val-sigmas 0.05,0.15,0.45,1.5,5.0 \
  > outputs/reports/single_calibrated.log 2>&1
