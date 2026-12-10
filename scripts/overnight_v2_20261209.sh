#!/usr/bin/env bash
# 2026-12-09 修正版夜间队列 v2
#
# 12-08 v1 的失误：重发时漏了 SST_SHARE_FEATURES=1 与 --ratio-min 0 --ratio-max 1，
# 导致 ckpt 丢了 context_projection（全局特征注入），5k 微调把模型拆坏（case40 RMSE 0.386→1.28），
# 45k 地形跑也不是基线的可比对象。v2 全部按 45k 基线 config.yaml 逐项对齐。
#
# 与基线的唯一已知差异：4 卡（等效 batch 8）vs 基线 6 卡（12）。
set -u
cd /data1/user/lz/SST_Diffusion_Temperol || exit 1
export SST_SHARE_FEATURES=1
PY=/home/lz/miniconda3/envs/pytorch/bin/python
BASE=outputs/experiments/20261208_0543_llc_full_b1_resjoint_pmm0.6
LOGD=outputs/reports
LOG=$LOGD/overnight_v2.log
GPU=0,5,6,7
log(){ echo "[$(date '+%m-%d %H:%M')] $*" >> "$LOG"; }
COMMON=(--stage llc --frames 12 --fusion --target last --center global --residual
        --sigma-data 0.22 --no-min-vis --ratio-min 0 --ratio-max 1
        --batch 2 --accum 1 --lr 0.000122 --p-mean -0.6 --bf16
        --ema-halflife 10 --joint-ratio 0.2)

log "v2 启动，等待残留评估进程退出"
while pgrep -f "recon_full_llc.py" >/dev/null; do sleep 60; done
sleep 10
log "开始"

exp_of(){ ls -d outputs/experiments/*_"$1" 2>/dev/null | tail -1; }

# 0. 冒烟：确认热启动后 context_projection 保留、损失有限
log "冒烟 200 步（含 share_features）"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py "${COMMON[@]}" --static-geo --init-from "$BASE/ckpt_last.pt" \
  --steps 200 --tag smoke_v2_geo >> "$LOGD/smoke_v2_geo.log" 2>&1
rc=$?
if [ $rc -ne 0 ] || ! grep -q "step 200/200" "$LOGD/smoke_v2_geo.log"; then
  log "冒烟失败 exit=$rc，终止"; exit 1
fi
log "冒烟通过"

# 1. 干净 5k 对照
for arm in ctrl_v2 geo_v2; do
  extra=(); [ "$arm" = geo_v2 ] && extra=(--static-geo)
  log "训练 5k $arm"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
    train.py "${COMMON[@]}" "${extra[@]}" --init-from "$BASE/ckpt_last.pt" \
    --steps 5000 --tag "ft5k_$arm" >> "$LOGD/ft5k_$arm.log" 2>&1
  log "5k $arm 结束 exit=$?"
done

# 2. 评估两臂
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
for arm in ctrl_v2 geo_v2; do
  d=$(exp_of "ft5k_$arm"); log "评估 $arm ← $d"
  eval_arm "$arm" "$d/ckpt_last.pt"
done

# 3. 地形全量 45k
log "开始 45k 地形全量训练"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
  train.py "${COMMON[@]}" --static-geo --steps 45000 --keep-every 5000 \
  --tag full45k_geo_v2 >> "$LOGD/full45k_geo_v2.log" 2>&1
log "45k 地形训练结束 exit=$?"

# 4. 梯度匹配损失 5k ×2（与 ctrl_v2 配对）
for w in 0.1 0.5; do
  tag="ft5k_gw$(echo $w | tr -d '.')_v2"
  log "梯度损失 5k gw=$w"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -m torch.distributed.run --nproc_per_node=4 --standalone \
    train.py "${COMMON[@]}" --grad-weight "$w" --init-from "$BASE/ckpt_last.pt" \
    --steps 5000 --tag "$tag" >> "$LOGD/$tag.log" 2>&1
  log "梯度损失 $tag 结束 exit=$?"
done
log "全部完成"
