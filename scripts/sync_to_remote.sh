#!/usr/bin/env bash
# 一键同步：本地仓库 → 远端服务器（代码 + 配置 + vendor + .git，不含 cache/outputs）。
#
# 用法:
#   bash scripts/sync_to_remote.sh             # 只同步代码并验证远端环境
#   bash scripts/sync_to_remote.sh --data      # 同步后在远端重建 LLC 缓存与距平缓存（约 52 GB / 20 分钟）
#   bash scripts/sync_to_remote.sh --dry-run   # 只列出将传输的文件，不落盘
#
# 可用环境变量覆盖: HOST REMOTE_DIR DATA_ROOT PY
#   HOST=lz@10.16.46.215
#   REMOTE_DIR=/mnt/disk_x/lz/SST_Diffusion_Temperol
#   DATA_ROOT=/mnt/disk_x/lz/SST_Data
#   PY=/home/lz/miniconda3/envs/pytorch/bin/python
set -euo pipefail

HOST="${HOST:-lz@10.16.46.215}"
REMOTE_DIR="${REMOTE_DIR:-/mnt/disk_x/lz/SST_Diffusion_Temperol}"
DATA_ROOT="${DATA_ROOT:-/mnt/disk_x/lz/SST_Data}"
PY="${PY:-/home/lz/miniconda3/envs/pytorch/bin/python}"
LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DRY=0; DATA=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --data)    DATA=1 ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "未知参数: $a（可用: --data --dry-run）" >&2; exit 2 ;;
  esac
done

# 注意: 不使用 --delete。远端可能有你在那边直接改的代码，同步不应覆盖删除。
RSYNC=(rsync -av --exclude 'cache' --exclude 'outputs' --exclude '__pycache__' --exclude '*.log')
[[ $DRY == 1 ]] && RSYNC+=(--dry-run)

echo "[1/3] 同步代码 $LOCAL → $HOST:$REMOTE_DIR"
"${RSYNC[@]}" "$LOCAL/" "$HOST:$REMOTE_DIR/"

if [[ $DRY == 1 ]]; then
  echo "dry-run 结束，未写入远端。"
  exit 0
fi

echo "[2/3] 远端环境检查"
ssh "$HOST" "cd '$REMOTE_DIR' && mkdir -p outputs && SST_DATA_ROOT='$DATA_ROOT' '$PY' -c 'from training import grids; import torch; print(grids.LLC_GRID_NC); print(\"torch\", torch.__version__, \"gpus\", torch.cuda.device_count())'"

if [[ $DATA == 1 ]]; then
  echo "[3/3] 远端重建缓存（LLC 26 GB + 距平 26 GB，约 20 分钟）"
  ssh "$HOST" "cd '$REMOTE_DIR' && export SST_DATA_ROOT='$DATA_ROOT' && mkdir -p outputs && '$PY' scripts/build_cache.py --source llc --workers 6 2>&1 | tee outputs/build_cache_llc.log && '$PY' scripts/prepare_uncond_llc.py --out outputs/reports/20261211_llc_anom/data_24x1h --frames 24 --stride 1 2>&1 | tee outputs/prepare_uncond_llc.log && '$PY' scripts/diag_llc_hourly_climatology.py 2>&1 | tee outputs/diag_llc_hourly.log && '$PY' scripts/build_llc_anomaly_cache.py --domain outputs/reports/20261211_llc_anom/data_24x1h/domain.npz 2>&1 | tee outputs/build_llc_anom.log"
else
  echo "[3/3] 跳过数据准备（加 --data 执行）"
fi

echo "完成。远端目录: $HOST:$REMOTE_DIR"
