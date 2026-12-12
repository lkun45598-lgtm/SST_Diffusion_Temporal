#!/usr/bin/env bash
# Stage 1 单帧 tile 先验的 50 步冒烟。远端执行：bash scripts/launch_stage1_smoke.sh
# 注意：train_uncond.py 在无 --resume 时要求输出目录不存在（out.mkdir(exist_ok=False)），
# 所以这里不能预先创建 $OUT；日志写到独立的 outputs/logs/。
set -euo pipefail
cd /mnt/disk_x/lz/SST_Diffusion_Temperol
export CUDA_VISIBLE_DEVICES=2,5,0,3
OUT=outputs/experiments/20261212_llc_uncond_anom_tile_smoke2
LOG=outputs/logs/stage1_smoke2.log
mkdir -p outputs/logs
nohup /home/lz/miniconda3/envs/pytorch/bin/torchrun --nproc_per_node=4 --master_port=29531 \
  train_uncond.py \
  --manifest outputs/reports/20261211_llc_anom/data_24x1h/manifest.json \
  --config configs/model/uncond_edm_anom_tile.yaml \
  --out "$OUT" --steps 50 --batch 8 --accum 2 --frames 1 \
  --bf16 --grad-ckpt --workers 4 --save-every 25 --val-every 25 \
  > "$LOG" 2>&1 &
echo "launched pid $! log $LOG"
