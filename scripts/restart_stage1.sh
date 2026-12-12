#!/usr/bin/env bash
# 停掉旧的两组（batch 2 / 16），用新 batch（4 / 32）重启。
set -uo pipefail
cd /mnt/disk_x/lz/SST_Diffusion_Temperol
pkill -f "train_uncond.py" || true
sleep 10
pgrep -af "train_uncond.py" || echo "旧进程已清空"
bash scripts/launch_stage1_full.sh
bash scripts/launch_stage1_tile.sh
