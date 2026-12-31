# SST Diffusion Temporal

南海北部逐小时 SST 缺测重建。模型以连续 12 个逐小时 JAXA SST 观测及观测掩码为条件，重建目标小时（第 12 帧）：

**LLC 90k 条件扩散预训练 → JAXA 5000 步微调 → 第 2048 步 EMA（JAXA 2048 EMA）**

输入为目标小时及过去 11 小时共 12 帧逐小时 JAXA SST 的可见观测与观测掩码。
网格为 701×951，范围 104–123°E、15–29°N，间距 0.02°，数组第 0 行在北，温度统一为 °C。

## 模型

- **全局粗场分支**：把 12 帧可见观测按块统计到 88×120（每帧可见 SST 均值、观测覆盖率、有效海域比例），
  经全局 U-Net 输出目标时刻 88×120 粗场；辅助损失使用遮挡前每个粗格内有效观测的均值（空粗格不计）。
- **局部条件 EDM 分支**：原始分辨率 256×256 patch，SongUNet 以「原观测温度 − 粗场」为残差标签，
  对加噪残差去噪；推理从噪声采样残差，加回粗场并精确保留可见观测。
- **特征注入**：设置 `SST_SHARE_FEATURES=1` 时，全局 U-Net 特征经零初始化 1×1 投影注入局部网络 32×32 特征层。
- 粗场在构造残差与数值条件时 detach；粗场辅助损失权重 `aux_weight=1`，`grad_weight=0`。
- σ_data=0.22，P_mean=-0.6，P_std=1.2；12 帧按通道拼入条件（`temporal=false`）。

## 代码结构

```text
train.py                     # LLC 预训练（条件 EDM，fusion + residual）
jaxa_finetune/
  train_long.py              # JAXA 微调（LLC 90k → 5000 步，含里程碑保存）
  validation_curve.py        # 固定 64 日期 VAL 面板，选出 2048 EMA
  full_test.py               # 4424 小时整域 TEST（llc90k vs ft2048ema，K4/Heun24）
  audit_full_test.py         # 独立 CPU 验收
training/                    # 模型（cond_edm / global_branch / global_attn / temporal）、数据集、云掩码
scripts/                     # 缓存构建、评估、整域推理
configs/                     # 模型配置与归一化统计
docs/data_protocol.md        # 原始数据来源、网格与缓存协议
```

## 环境与依赖

实测环境为 Linux、Python 3.10、PyTorch 2.6.0 + CUDA 12.4。请按 CUDA 环境安装 PyTorch，再安装本项目依赖。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/NVlabs/edm.git vendor/edm
git -C vendor/edm checkout 008a4e5316c8e3bfe61a62f874bddba254295afb
```

模型复用此版本的 NVIDIA EDM SongUNet。EDM 依赖遵循其自身许可条款，见上游仓库的 LICENSE.txt。

## 数据与缓存

训练和推理使用项目根目录下的 `cache/`。可复用已经构建的缓存目录。

```bash
ln -s /path/to/prepared_cache cache
```

缓存需包含以下内容。

```text
cache/
  target_mask.npz
  llc/
    index.json
    sst.dat
    stats.dat
    done.npy
  jaxa/
    index.json
    sst.dat
    ql.dat
    stats.dat
    done.npy
```

`sst.dat` 为 float32 memmap，形状为帧数×701×951，`ql.dat` 为 uint8。`index.json` 记录时间，`done.npy` 标记完成的缓存帧。
原始数据来源、网格映射和缓存构建脚本见 `docs/data_protocol.md`、`scripts/build_cache.py` 和 `scripts/build_target_mask.py`；构建脚本顶部的数据源路径需按存储环境配置。
归一化来自 LLC train：`mu=26.630751101229112`，`scale=3.082244463372599`（`configs/data/norm.yaml`）。

JAXA 按时间顺序 8:1:1 划分（UTC）：

| 分组 | 最早原时次 | 最晚原时次 | 合法 12 小时窗口起点数 |
|---|---|---|---:|
| TRAIN | 2015-07-07 00:00 | 2023-05-02 06:00 | 20,587 |
| VAL | 2023-05-02 07:00 | 2024-04-14 07:00 | 5,693 |
| TEST | 2024-04-14 08:00 | 2025-03-30 23:00 | 4,424 |

## 1. LLC 预训练（90k）

四卡 DDP，每卡 batch 2（等效 batch 8），bf16，lr 1e-4，`--residual --sigma-data 0.22 --p-mean -0.6 --p-std 1.2`，必须设置 `SST_SHARE_FEATURES=1`。先训练 45,000 步，再用 `--resume` 续训到累计 90,000 步。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
SST_SHARE_FEATURES=1 \
torchrun --standalone --nproc_per_node=4 train.py \
  --stage llc --frames 12 --fusion --center global --target last \
  --residual --no-min-vis --ratio-min 0 --ratio-max 1 --split train \
  --batch 2 --accum 1 --workers 2 --joint-ratio 0 --bf16 \
  --p-mean -0.6 --p-std 1.2 --sigma-data 0.22 --lr 0.0001 \
  --steps 45000 --save-every 1000 --keep-every 5000 \
  --tag llc_full_b1_resjoint_pmm0.6
```

正式权重：`outputs/experiments/20261213_1907_llc_llc_full_b1_resjoint_pmm0.6_ext90k/ckpt_step090000.pt` 的 `model` 字段。

## 2. JAXA 微调（5000 步）

从 LLC 90k 的 `model` 权重出发，全模型在 JAXA 上微调 5000 次更新：四卡 DDP，每卡 batch 1 × accum 3（等效 batch 12），lr 1e-5，bf16，梯度裁剪 1，保留里程碑检查点。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SST_SHARE_FEATURES=1 \
torchrun --standalone --nproc_per_node=4 jaxa_finetune/train_long.py \
  --stage jaxa --frames 12 --fusion --target last --center global --residual \
  --no-min-vis --ratio-min 0 --ratio-max 1 \
  --init-from outputs/experiments/20261213_1907_llc_llc_full_b1_resjoint_pmm0.6_ext90k/ckpt_step090000.pt \
  --init-weights model \
  --sigma-data 0.22 --p-mean -0.6 --p-std 1.2 \
  --lr 0.00001 --batch 1 --accum 3 --bf16 --joint-ratio 0 \
  --steps 5000 --save-every 256 \
  --save-steps 32 128 256 512 1024 2048 3072 4096 5000 \
  --memory-fraction 0.55 \
  --output-dir outputs/experiments/20261222_2154_jaxa_llc90k_direct_finetune5000_v1 \
  --tag jaxa_ft5000
```

正式权重：`outputs/experiments/20261222_2154_jaxa_llc90k_direct_finetune5000_v1/ckpt_step002048.pt` 的 `ema` 字段。

## 3. 固定验证选点

64 个按日期隔离的 VAL patch（按 12 小时观测支持分 4 档，每档 16 例），K4、Heun24、FP32、相同种子，评估各检查点并选出 VAL Q5 RMSE 与 IMSE 最低者。

```bash
python jaxa_finetune/validation_curve.py prepare
python jaxa_finetune/validation_curve.py evaluate --ckpt <ckpt_stepXXXXXX.pt> --step 2048 --weights ema
```

| 权重 | VAL Q5 RMSE (°C) | VAL IMSE (°C²) |
|---|---:|---:|
| LLC 90k（step 0，model） | 0.624117 | 0.386607 |
| 2048 EMA（选中） | 0.549277 | 0.300223 |

## 4. 完整 TEST

4424 个整域小时（230 个 UTC 日期，原生 701×951），人工遮挡原 Q5 像元，K4、Heun24，比较 LLC 90k 与 JAXA 2048 EMA。

```bash
python jaxa_finetune/full_test.py prepare
python jaxa_finetune/full_test.py controller
python jaxa_finetune/audit_full_test.py
```

## 正式 TEST 结果

Q5 人工遮挡像元为主口径，共 282,240,403 个有效格点时次；RMSE 为全部计分格点合并后的误差，IMSE 为面积加权积分平方误差。

| 评估区域 | LLC 90k RMSE (°C) | JAXA 2048 EMA RMSE (°C) | 降幅 | LLC 90k IMSE (°C²) | 2048 EMA IMSE (°C²) |
|---|---:|---:|---:|---:|---:|
| Q5 总体 | 0.843815 | 0.658018 | 22.02% | 0.701935 | 0.428322 |
| Q4 及以上 | 0.893703 | 0.759093 | 15.06% | 0.790151 | 0.572338 |
| Q5 同位连续 12 小时无观测 | 1.007999 | 0.774844 | 23.13% | 1.001985 | 0.594030 |
| Q5 深缺 D12≥25 原生网格 | 1.298369 | 0.986473 | 24.02% | 1.661540 | 0.962151 |

- Q5 总体 MAE 0.543795 → 0.431561 °C，平均偏差 −0.119498 → +0.039483 °C；3919/4424（88.58%）时次的 Q5 RMSE 改善。
- 4000 次配对 UTC 日期重抽样，ΔRMSE 的 95% 区间 [−0.204142, −0.167684] °C。
- 结构：东西向有符号温差 RMSE 0.187919 → 0.198498 °C，相关 0.101212 → 0.065633，幅度比 0.336075 → 0.478247；南北向 RMSE 0.211992 → 0.221943 °C，相关 0.107764 → 0.071324，幅度比 0.324783 → 0.445864。
- 小时变化：4368 对连续小时、149,288,513 个格点，小时增量 RMSE 0.831537 → 0.726520 °C，相关 0.051565 → 0.076993，幅度比 2.476418 → 2.139935（零变化参考误差 0.317072 °C）。

微调大幅降低了整体温度误差（RMSE −22.02%，IMSE −38.98%），但相邻格点温差的位置与符号准确性、逐小时变化恢复仍然较弱，仍是未解决的问题。上述指标仅针对原可见 JAXA 人工遮挡区域，天然缺测区没有参考温度。
