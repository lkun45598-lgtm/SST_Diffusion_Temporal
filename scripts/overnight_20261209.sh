#!/usr/bin/env bash
# 2026-12-09 夜间队列：地形通道干净消融 + 高频损失变体 + 地形全量训练
#
# 背景：12-08 21:09 启动的 ft5k_ctrl / ft5k_geo 用的是 sigma_data=1.0、residual=false、
# min_vis=true，与 45k 基线（sigma_data=0.22、residual=true、no-min-vis）不一致，
# 不能当基线的微调对照。本脚本等它们自然结束后，按基线真实超参重发，
# 并把它们记为「配置不符的历史结果」。
#
# 顺序（按信息价值）：
#   0. 等待现有链退出
#   1. 干净 5k 对照：ctrl / geo（唯一差别 --static-geo）
#   2. 6 case 整场推理 K=8 + 粗糙度 / 空区 / 无学习基线诊断（两臂各一套）
#   3. 地形全量训练：45k 从头（与 45k 基线同超参，仅多 --static-geo）
#   4. 梯度匹配损失 5k ×2（gw=0.1 / 0.5，与干净 ctrl 配对）
#   5. 新增 ckpt 的单 case 快评（K=4）
set -u
cd /data1/user/lz/SST_Diffusion_Temperol || exit 1
PY=/home/lz/miniconda3/envs/pytorch/bin/python
BASE=outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6
LOGD=outputs/reports
LOG=$LOGD/overnight_20261209.log
mkdir -p "$LOGD"
log(){ echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
GPU=0,5,6,7
COMMON=(--stage llc --frames 12 --fusion --target last --center global --residual
        --sigma-data 0.22 --no-min-vis --batch 2 --accum 1 --lr 0.000122
        --p-mean -0.6 --bf16 --ema-halflife 10 --joint-ratio 0.2)

log "队列启动，等待 ft5k 链退出"
while pgrep -f "train.py --stage llc --frames 12 --fusion --target last --center global" >/dev/null; do
  sleep 60
done
sleep 20
log "现有链已退出"

exp_of(){ ls -d outputs/experiments/*_"$1" 2>/dev/null | tail -1; }

# ---------- 0.5 冒烟：确认 residual+geo 热启动与损失有限 ----------
log "冒烟：residual + static-geo 热启动 200 步"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py "${COMMON[@]}" --static-geo --init-from "$BASE/ckpt_last.pt" \
  --steps 200 --tag smoke_b1_geo >> "$LOGD/smoke_b1_geo.log" 2>&1
rc=$?
log "冒烟 exit=$rc"
if [ $rc -ne 0 ] || ! grep -q "step 200/200" "$LOGD/smoke_b1_geo.log"; then
  log "冒烟失败，终止队列（见 smoke_b1_geo.log）"
  exit 1
fi

# ---------- 1. 干净 5k 对照 ----------
for arm in ctrl_b1 geo_b1; do
  extra=()
  [ "$arm" = geo_b1 ] && extra=(--static-geo)
  log "训练 5k $arm"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
    train.py "${COMMON[@]}" "${extra[@]}" --init-from "$BASE/ckpt_last.pt" \
    --steps 5000 --tag "ft5k_$arm" >> "$LOGD/ft5k_$arm.log" 2>&1
  log "5k $arm 结束 exit=$?"
done

# ---------- 2. 评估 ----------
eval_arm(){  # $1 = 标签(ctrl_b1|geo_b1)，$2 = ckpt
  local arm=$1 ckpt=$2 out=$LOGD/full_llc_$1 i=0
  mkdir -p "$out"
  for c in 40 160 400 520 640 760; do
    g=$(echo "$GPU" | cut -d, -f$((i % 4 + 1)))
    CUDA_VISIBLE_DEVICES=$g "$PY" scripts/recon_full_llc.py --ckpt "$ckpt" --sample "$c" \
      --split test --out "$out" --k 8 > "$LOGD/recon_${arm}_case$c.log" 2>&1 &
    i=$((i + 1))
    if [ $((i % 4)) -eq 0 ]; then wait; fi
  done
  wait
  "$PY" scripts/diag_roughness.py --dir "$out" --tag "_$arm" > "$LOGD/roughness_$arm.log" 2>&1
  "$PY" scripts/diag_empty_region.py --dir "$out" --out "$LOGD/empty_region_$arm" > "$LOGD/empty_$arm.log" 2>&1
  "$PY" scripts/eval_static_baseline.py --dir "$out" --out "$LOGD/static_baseline_$arm" > "$LOGD/static_$arm.log" 2>&1
  log "评估 $arm 结束"
}
for arm in ctrl_b1 geo_b1; do
  d=$(exp_of "ft5k_$arm")
  log "评估 $arm ← $d"
  eval_arm "$arm" "$d/ckpt_last.pt"
done

# ---------- 3. 地形全量训练 45k ----------
log "开始 45k 地形全量训练"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py --stage llc --frames 12 --fusion --target last --center global --residual \
  --sigma-data 0.22 --no-min-vis --static-geo --batch 2 --accum 1 --lr 0.000122 \
  --p-mean -0.6 --bf16 --ema-halflife 10 --joint-ratio 0.2 --steps 45000 \
  --keep-every 5000 --tag full45k_geo_b1 >> "$LOGD/full45k_geo_b1.log" 2>&1
log "45k 地形训练结束 exit=$?"

# ---------- 4. 梯度匹配损失 ----------
for w in 0.1 0.5; do
  tag="ft5k_gw$(echo $w | tr -d '.')_b1"
  log "梯度损失 5k gw=$w"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
    train.py "${COMMON[@]}" --grad-weight "$w" --init-from "$BASE/ckpt_last.pt" \
    --steps 5000 --tag "$tag" >> "$LOGD/$tag.log" 2>&1
  log "梯度损失 $tag 结束 exit=$?"
done

# ---------- 5. 新 ckpt 单 case 快评 ----------
for tag in full45k_geo_b1 ft5k_gw01_b1 ft5k_gw05_b1; do
  d=$(exp_of "$tag")
  [ -z "$d" ] && { log "缺 $tag，跳过快评"; continue; }
  out=$LOGD/quick_$tag
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/recon_full_llc.py --ckpt "$d/ckpt_last.pt" \
    --sample 160 --split test --out "$out" --k 4 > "$LOGD/quick_$tag.log" 2>&1
  log "快评 $tag 结束 exit=$?"
done

log "全部完成"
