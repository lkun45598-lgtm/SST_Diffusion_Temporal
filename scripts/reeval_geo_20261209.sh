#!/usr/bin/env bash
# 补跑地形两组的整场评估（夜间队列里因 recon 脚本不支持 30 通道而失败）。
set -u
cd /data1/user/lz/SST_Diffusion_Temperol || exit 1
PY=/home/lz/miniconda3/envs/pytorch/bin/python
LOGD=outputs/reports
LOG=$LOGD/reeval_geo.log
GPU=0,5,6,7
log(){ echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }

eval_arm(){
  local arm=$1 ckpt=$2 out=$LOGD/full_llc_$1 i=0
  mkdir -p "$out"
  for c in 40 160 400 520 640 760; do
    g=$(echo "$GPU" | cut -d, -f$((i % 4 + 1)))
    CUDA_VISIBLE_DEVICES=$g "$PY" scripts/recon_full_llc.py --ckpt "$ckpt" --sample "$c" \
      --split test --out "$out" --k 8 > "$LOGD/recon_${arm}_case$c.log" 2>&1 &
    i=$((i + 1)); [ $((i % 4)) -eq 0 ] && wait
  done
  wait
  "$PY" scripts/diag_roughness.py --dir "$out" --tag "_$arm" > "$LOGD/roughness_$arm.log" 2>&1
  "$PY" scripts/diag_empty_region.py --dir "$out" --out "$LOGD/empty_region_$arm" > "$LOGD/empty_$arm.log" 2>&1
  "$PY" scripts/eval_static_baseline.py --dir "$out" --out "$LOGD/static_baseline_$arm" > "$LOGD/static_$arm.log" 2>&1
  log "评估 $arm 结束"
}

for arm in geo_b1 full45k_geo_b1; do
  d=$(ls -d outputs/experiments/*_"$arm" | tail -1)
  log "评估 $arm ← $d"
  eval_arm "$arm" "$d/ckpt_last.pt"
done
log "全部完成"
