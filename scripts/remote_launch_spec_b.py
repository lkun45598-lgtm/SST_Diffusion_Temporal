#!/usr/bin/env bash
# B 臂：谱损失对照，从零训练。
# 与本地 stage A 逐项对齐：world 4、batch 16、accum 2（有效 128）、seed 20261210，
# 因此每一步看到的样本序列与 stage A 完全一致；唯一差异是 --spectral-lam 0.1。
# 先跑到 10000 步（可在 5000/10000 两个公共点上和 stage A 比较），后续若要延长，
# 用 ckpt_last 加 --resume 并把 --steps 改大即可（resume 不校验 steps）。
set -euo pipefail
cd /home/lz/SST_Diffusion_Temperol
mkdir -p outputs/reports outputs/experiments

CUDA_VISIBLE_DEVICES=0,1,2,3 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
setsid nohup /home/lz/miniconda3/envs/pytorch/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=4 \
  train_uncond.py \
  --config configs/model/uncond_edm_multiscale_calibrated_single.yaml \
  --manifest outputs/reports/20261210_uncond24/data_24x1h_remote/manifest.json \
  --out outputs/experiments/20261211_llc_uncond_single_spec_b128_scratch \
  --steps 20000 --batch 16 --accum 2 --workers 0 --bf16 --grad-ckpt \
  --save-every 100 --val-every 500 --val-n 64 \
  --sigma-data 0.294 --clip-grad 10 \
  --spectral-lam 0.1 --spectral-bands 3,9,21 \
  --val-sigmas 0.05,0.15,0.45,1.5,5.0 \
  > outputs/reports/spec_b128_scratch.log 2>&1 &

echo "launched pid $!"
