#!/usr/bin/env bash
# 远端（10.16.114.50，8x4090）整场扩散实验的同步 / 启动 / 核验。
#
#   ./scripts/remote_run.sh sync
#   ./scripts/remote_run.sh launch <config> <steps> <gpus> <outname>
#   ./scripts/remote_run.sh status [logname]
#   ./scripts/remote_run.sh local-status
#
# 启动后会等 60 s 再读日志，确认进程真的在推进（之前出现过停在 step 1 的情况）。
set -euo pipefail

HOST=10.16.114.50
REPO=/home/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
TORCHRUN=/home/lz/miniconda3/envs/pytorch/bin/torchrun
MANIFEST=outputs/reports/20261210_uncond24/data_24x1h_remote/manifest.json
LOCAL_ROOT=$(cd "$(dirname "$0")/.." && pwd)
FILES=(train_uncond.py training/uncond_edm.py training/uncond_dataset.py training/temporal.py)

usage() { sed -n '2,12p' "$0"; exit 1; }

case "${1:-}" in
  sync)
    cd "$LOCAL_ROOT"
    for f in "${FILES[@]}"; do
      echo "scp $f"
      scp -o BatchMode=yes "$f" "$HOST:$REPO/$f"
    done
    for c in configs/model/uncond_edm_full.yaml configs/model/uncond_edm_full_pstd13.yaml; do
      [ -f "$c" ] || continue
      echo "scp $c"
      scp -o BatchMode=yes "$c" "$HOST:$REPO/$c"
    done
    echo "--- md5 对比 ---"
    for f in "${FILES[@]}"; do
      a=$(md5sum "$f" | cut -d' ' -f1)
      b=$(ssh -o BatchMode=yes "$HOST" "md5sum $REPO/$f 2>/dev/null | cut -d' ' -f1")
      [ "$a" = "$b" ] && echo "OK   $f" || echo "DIFF $f  local=$a remote=$b"
    done
    ;;

  launch)
    [ $# -ge 5 ] || usage
    CONFIG=$2; STEPS=$3; GPUS=$4; OUTNAME=$5
    LOG="outputs/${OUTNAME}.log"

    # 远端产物目录不能已存在，避免覆盖旧实验
    if ssh -o BatchMode=yes "$HOST" "test -d $REPO/outputs/experiments/$OUTNAME"; then
      echo "远端已存在 outputs/experiments/$OUTNAME，停止（不覆盖旧结果）" >&2
      exit 1
    fi
    if ! ssh -o BatchMode=yes "$HOST" "test -f $REPO/$CONFIG"; then
      echo "远端缺少 $CONFIG，先跑 ./scripts/remote_run.sh sync" >&2
      exit 1
    fi

    echo "启动：config=$CONFIG steps=$STEPS gpus=$GPUS out=$OUTNAME"
    ssh -o BatchMode=yes "$HOST" \
      "cd $REPO && CUDA_VISIBLE_DEVICES=$GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       nohup $TORCHRUN --nproc_per_node=$(awk -F, '{print NF}' <<<"$GPUS") --master_port=29551 \
       train_uncond.py --config $CONFIG --manifest $MANIFEST \
       --out outputs/experiments/$OUTNAME --steps $STEPS --batch 2 --accum 3 \
       --bf16 --grad-ckpt --val-every 100 --val-n 8 --workers 2 --device cuda \
       --sigma-data 1.0 > $LOG 2>&1 & echo \$!"

    echo "等待 60 s 后核验…"
    sleep 60
    "$0" status "$OUTNAME"
    ;;

  status)
    LOGNAME=${2:-}
    [ -n "$LOGNAME" ] || { echo "需要日志名"; exit 1; }
    echo "--- 远端日志（$LOGNAME）"
    ssh -o BatchMode=yes "$HOST" "tail -5 $REPO/outputs/${LOGNAME}.log 2>&1" || true
    echo "--- 远端显存"
    ssh -o BatchMode=yes "$HOST" \
      "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"
    ;;

  local-status)
    LOGNAME=${2:-llc_uncond_full_b2_500}
    echo "--- 本地日志（$LOGNAME）"
    tail -5 "$LOCAL_ROOT/outputs/${LOGNAME}.log" 2>/dev/null || echo "没有该日志"
    echo "--- 本地显存"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    ;;

  *) usage ;;
esac
