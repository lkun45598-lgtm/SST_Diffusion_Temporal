#!/usr/bin/env bash
# 在远端 10.16.114.50 (sustocean) 启动 24 帧校准版 baseline（GPU 4-7）。
# 前置：代码、cache/llc、data_24x1h_remote 已同步好。
set -euo pipefail
cd /home/lz/SST_Diffusion_Temperol
mkdir -p outputs/reports outputs/experiments
CUDA_VISIBLE_DEVICES=4,5,6,7 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/lz/miniconda3/envs/pytorch/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
  train_uncond.py \
  --config configs/model/uncond_edm_multiscale_calibrated.yaml \
  --manifest outputs/reports/20261210_uncond24/data_24x1h_remote/manifest.json \
  --out outputs/experiments/20261210_llc_uncond24_calibrated_b12 \
  --steps 5000 --batch 1 --accum 3 --workers 0 --bf16 --frame-chunk 4 \
  --save-every 50 --val-every 250 --sigma-data 0.294 --clip-grad 0 \
  --val-sigmas 0.05,0.15,0.45,1.5,5.0 \
  > outputs/reports/calibrated_24_remote.log 2>&1
