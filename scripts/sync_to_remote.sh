#!/usr/bin/env bash
# 同步 LLC 缓存与远端版 manifest 到 10.16.114.50（sustocean）。
# 单独成脚本，避免长命令行在终端被换行拆断。
set -euo pipefail
cd /data1/user/lz/SST_Diffusion_Temperol
DEST=10.16.114.50:/home/lz/SST_Diffusion_Temperol
echo "[1/2] cache/llc ..."
rsync -a --info=progress2 \
  cache/llc/sst.dat cache/llc/index.json cache/llc/done.npy cache/llc/stats.dat \
  "$DEST/cache/llc/"
echo "[2/2] data_24x1h_remote ..."
rsync -a --info=progress2 \
  outputs/reports/20261210_uncond24/data_24x1h_remote/ \
  "$DEST/outputs/reports/20261210_uncond24/data_24x1h_remote/"
echo RSYNC_DONE
