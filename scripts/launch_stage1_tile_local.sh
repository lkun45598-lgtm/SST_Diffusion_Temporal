#!/usr/bin/env bash
# Stage 1 对照臂（本地 6x4090）：tile 256 单帧距平先验。
# 有效 batch = 16(每卡) x 1(accum) x 6(GPU) = 96。
set -euo pipefail
cd /data1/user/lz/SST_Diffusion_Temperol
export CUDA_VISIBLE_DEVICES=0,1,2,3,5,6
OUT=outputs/experiments/20261212_llc_uncond_anom_tile_s1c
LOG=outputs/logs/stage1_tile_local.log
mkdir -p outputs/logs
nohup /home/lz/miniconda3/envs/pytorch/bin/torchrun --nproc_per_node=6 --master_port=29561 \
  train_uncond.py \
  --manifest outputs/reports/20261211_llc_anom/data_24x1h/manifest.json \
  --config configs/model/uncond_edm_anom_tile.yaml \
  --out "$OUT" --steps 30000 --batch 16 --accum 1 --frames 1 \
  --bf16 --grad-ckpt --workers 2 --save-every 1000 --val-every 1000 \
  > "$LOG" 2>&1 &
echo "launched pid $! log $LOG"
