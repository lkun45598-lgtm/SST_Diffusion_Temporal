#!/bin/bash
# 等 4090 上 P_mean=2.0/2.8 跑完 → 评估 3k → 若最好者 RMSE < 1.2 的 0.413，则把 A100 的 b1_pm12 换成它
cd /data1/user/lz/SST_Diffusion_Temperol
PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH
BASE=0.413   # P_mean=1.2 @3k 单样本 RMSE
log(){ echo "$(date '+%F %T') $*"; }

while pgrep -f "[b]ash outputs/sweep_queue.sh" >/dev/null; do sleep 60; done
log "4090 队列结束"

best_pm=1.2; best_r=$BASE; g=1
for pm in 2.0 2.8; do
  t=${pm/./}; D=$(ls -d outputs/experiments/*sweep_4090_pm${t} 2>/dev/null | head -1)
  [ -f "$D/ckpt_step003000.pt" ] || { log "pm $pm 缺 3k ckpt，跳过"; continue; }
  CUDA_VISIBLE_DEVICES=$g $PY scripts/evaluate.py --ckpt $D/ckpt_step003000.pt --mode sample --n 8 \
    --reinject --weights model --tag 4090_pm${t}_s3000 > outputs/ev_pm${t}_3000.log 2>&1 &
  g=$((g+1))
done
wait
for pm in 2.0 2.8; do
  t=${pm/./}
  line=$(grep -E "^- (RMSE|梯度|高频)" outputs/ev_pm${t}_3000.log | tr '\n' ' ')
  r=$(grep -oP "^- RMSE \K[0-9.]+" outputs/ev_pm${t}_3000.log)
  log "pm $pm @3k: $line"
  [ -n "$r" ] && awk "BEGIN{exit !($r < $best_r)}" && { best_pm=$pm; best_r=$r; }
done
log "最佳 P_mean=$best_pm RMSE=$best_r（基准 1.2 = $BASE）"

if [ "$best_pm" = "1.2" ]; then log "1.2 仍最好，A100 不动"; exit 0; fi

t=${best_pm/./}
ssh -o BatchMode=yes lz@10.16.46.215 "cd /mnt/disk_x/lz/SST_Data
P=\$(pgrep -f '[t]orch.distributed.run.*b1_pm12' | head -1); echo \"停止 b1_pm12 PID \$P: \$(tail -1 outputs/b1_pm12.log)\"
[ -n \"\$P\" ] && kill \$P
while pgrep -f '[t]rain.py.*b1_pm12' >/dev/null; do sleep 3; done; sleep 20
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
CUDA_VISIBLE_DEVICES=2,5,6,7 nohup /home/lz/miniconda3/envs/pytorch/bin/python -m torch.distributed.run --nproc_per_node=4 --standalone train.py --stage mur --patch 256 --batch 4 --accum 1 --steps 20000 --tag b1_pm${t} --center visible --norm-scale 1.244 --ema-halflife 10 --p-mean ${best_pm} --p-std 1.2 --keep-every 5000 > outputs/b1_pm${t}.log 2>&1 &
sleep 240; tail -2 outputs/b1_pm${t}.log" 2>&1 | grep -v -iE "post-quantum|store now|openssh.com"
log "A100 已切换到 P_mean=$best_pm"
