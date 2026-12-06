PY=/home/lz/miniconda3/envs/pytorch/bin/python
export LD_LIBRARY_PATH=/home/lz/miniconda3/lib:$LD_LIBRARY_PATH
cd /data1/user/lz/SST_Diffusion_Temperol
for pm in 2.0 2.8; do
  tag=sweep_4090_pm${pm/./}
  CUDA_VISIBLE_DEVICES=1,2,3,5 $PY -m torch.distributed.run --nproc_per_node=4 --standalone train.py \
    --stage mur --patch 256 --batch 4 --accum 1 --steps 3000 --tag $tag \
    --center visible --norm-scale 1.244 --ema-halflife 10 --p-mean $pm --p-std 1.2 \
    --keep-every 1000 --save-every 500 > outputs/$tag.log 2>&1
done
