# Frequency-aware Conditional Spatiotemporal EDM for SST Reconstruction

南海北部（NSCS）卫星海表温度缺测重建项目。用条件扩散模型从真实有效观测恢复云遮挡
缺失区，研究重点是**按扩散噪声等级与局部观测支持自适应调节不同尺度/方向的频率特征**，
以改善细尺度结构的重建。

## 状态（2026-12-04）

- Step 0 环境检查：完成（8×RTX 4090 24 GB，本机训练）。
- Step 1 数据清单：完成初版（见 `outputs/reports/data_inventory.md`）。
- 下一步：Step 2 建立 Dataset（NSCS 网格裁剪 + 归一化 + 掩码）。

## 三阶段

| 阶段 | 数据 | 任务 |
|---|---|---|
| Stage 1 | NSCS ROMS 逐日 SST | 单帧条件 EDM 预训练（学空间多尺度先验） |
| Stage 2 | LLC4320 表层逐小时 | 加零初始化 Temporal Adapter，11 帧联合重建 |
| Stage 3 | JAXA L3 真实卫星 | 自监督适配：只用真实有效观测，人工遮挡处算损失 |

## 数据（只读，不修改原始数据）

```
/data/NSCS_ocean_data/                       ROMS/COAWST 逐日 1994–2022，400×800 曲线网格，temp(°C)
  NSCS_expandgrdV3.nc                        静态网格 lon_rho/lat_rho/mask_rho
  dyn/coawst_avg_NNNNN.nc                    10592 个逐日文件，temp(s_rho,eta,xi)，表层取 s_rho 末位
/data/sst_data/sst_missing_value_imputation/jaxa_data/jaxa_extract_L3/   逐小时 0.02°，2015-07–2025-03
/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mur_sst/         全球 0.01° 逐日，2002-06–2026-11
/data/sst_data/sst_missing_value_imputation/Jaxa_Vaild/mitgcm_llc4320_sst/south_china_sea_north/
   layer_01/                                 LLC4320 表层（0.5 m）逐小时，2011-09-13–2012-11-15
```

详细字段、单位、时间轴见 `docs/data_protocol.md`。

## 目录

```
third_party/edm/    NVlabs/edm 官方代码（CC BY-NC-SA 4.0），只读，不就地改
training/           本项目新增模块：conditioning / temporal / frequency / wavelet / plotstyle
scripts/            check_environment.py, check_data.py, 未来的 run_experiment.sh
configs/            data / model / experiments 的 yaml
docs/               implementation_plan.md, data_protocol.md, edm_reuse.md
outputs/            reports/（数据清单、诊断）、experiments/<YYYYMMDD_HHMM_阶段_内容>/
cache/              预处理缓存（npy/memmap），不进 Git
```

## 环境

```bash
/home/lz/miniconda3/envs/pytorch/bin/python      # py3.10, torch 2.5.1+cu121, xarray, netCDF4
python scripts/check_environment.py
python scripts/check_data.py --out outputs/reports
```

GPU 共用：启动训练前先 `nvidia-smi`，未点明卡号不训练。

## 代码来源与许可

- NVIDIA EDM：`https://github.com/NVlabs/edm`，commit `008a4e5`，**CC BY-NC-SA 4.0**。
  本项目的派生代码继承该许可，仅限非商业研究使用，需保留署名。
- STeP：`https://github.com/zhangbingliang2019/STeP`，**仓库无 LICENSE 文件**，
  因此只借鉴结构思想，不复制代码。
- DIRECT / AsyDM-SST：仅作 SST 处理与评价方式参考，不作为代码基座。

## 硬性规则

详见 `AGENTS.md`。最重要三条：真值只取真实观测像素；没有诊断不下频率结论；
未过 Check 不进下一阶段。
