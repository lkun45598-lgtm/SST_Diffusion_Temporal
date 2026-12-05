# 条件 EDM Baseline Check（check_baseline.py）

小模型（Check 用）: model_channels=32, channel_mult=[1,2]，参数量 0.72 M，设备 cpu

- [OK] 前向形状 (4, 1, 64, 64)，条件 (4, 3, 64, 64)
- [OK] 输出有限 
- [OK] σ→0 时 D→x（c_skip→1） max|x−D|=1.96e-09
- [OK] σ→0 时条件影响≈0（条件不进 c_skip） max|D_cond−D_0|=3.20e-09
- [OK] σ≫σd 时对 x 的线性响应≈0 ΔD/Δx=0.000（应 <0.05）
- [OK] 损失有限且梯度有限 loss=0.8641，σ 均值=0.45，梯度范数=3.098e+00
- [OK] region 全 0 时损失为 0（计损受掩码控制） loss=0.000e+00
- [OK] Heun 采样形状/有限 8 步 1.5s，范围 [-5.84, 5.09]

### 小样本过拟合（200 步，lr=0.001，batch=4）
- step 1: loss 0.89588
- step 20: loss 0.24081
- step 40: loss 0.31931
- step 60: loss 0.18724
- step 80: loss 0.18794
- step 100: loss 0.23077
- step 120: loss 0.07956
- step 140: loss 0.06774
- step 160: loss 0.10898
- step 180: loss 0.16929
- step 200: loss 0.08949
- [OK] 过拟合损失显著下降 0.8959 → 0.0895（降 10.0×）

**结论：通过**