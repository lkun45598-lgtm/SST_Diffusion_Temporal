#!/usr/bin/env bash
# Stage 1 对照臂：tile 256 单帧距平先验（对齐论文 512km/128 的做法），4x A100。
# 远端执行：bash scripts/launch_stage1_tile.sh
# 有效 batch = 16(每卡) x 2(accum) x 4(GPU) = 128。
set -euo pipefail
cd /mnt/disk_x/lz/SST_Diffusion_Temperol
export CUDA_VISIBLE_DEVICES=1,4,6,7
OUT=outputs/experiments/20261212_llc_uncond_anom_tile_s1b
LOG=outputs/logs/stage1_tile.log
mkdir -p outputs/logs
nohup /home/lz/miniconda3/envs/pytorch/bin/torchrun --nproc_per_node=4 --master_port=29551 \
  train_uncond.py \
  --manifest outputs/reports/20261211_llc_anom/data_24x1h/manifest.json \
  --config configs/model/uncond_edm_anom_tile.yaml \
  --out "$OUT" --steps 30000 --batch 32 --accum 1 --frames 1 \
  --bf16 --grad-ckpt --workers 4 --save-every 1000 --val-every 1000 \
  > "$LOG" 2>&1 &
echo "launched pid $! log $LOG"
