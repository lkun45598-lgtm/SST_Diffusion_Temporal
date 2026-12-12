#!/usr/bin/env bash
# Stage 1 正式训练：整场单帧距平先验（full 951x701，padding 到 704x952），4x A100。
# 远端执行：bash scripts/launch_stage1_full.sh
# 有效 batch = 2(每卡) x 8(accum) x 4(GPU) = 64。
set -euo pipefail
cd /mnt/disk_x/lz/SST_Diffusion_Temperol
export CUDA_VISIBLE_DEVICES=2,5,0,3
OUT=outputs/experiments/20261212_llc_uncond_anom_full_s1b
LOG=outputs/logs/stage1_full.log
mkdir -p outputs/logs
nohup /home/lz/miniconda3/envs/pytorch/bin/torchrun --nproc_per_node=4 --master_port=29541 \
  train_uncond.py \
  --manifest outputs/reports/20261211_llc_anom/data_24x1h/manifest.json \
  --config configs/model/uncond_edm_anom.yaml \
  --out "$OUT" --steps 20000 --batch 4 --accum 4 --frames 1 \
  --bf16 --grad-ckpt --workers 4 --save-every 1000 --val-every 1000 \
  > "$LOG" 2>&1 &
echo "launched pid $! log $LOG"
