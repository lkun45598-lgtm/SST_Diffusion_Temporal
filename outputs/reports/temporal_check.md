# Temporal Adapter Check（check_temporal.py）

小模型：基础 0.72 M，adapter 新增 0.033 M（16×16 层）

- [OK] 初始化恒等（T>1，零初始化） max|Δ|=0.00e+00
- [OK] T=1 恒等 max|Δ|=0.00e+00
- [OK] ON 形状/有限 (10, 1, 32, 32)
- [OK] adapter 打开后，扰动一帧会影响同视频其它帧 max|Δ|=3.67e-01
- [OK] 无 adapter 时空间骨干逐帧独立（对照） max|Δ|=0.00e+00
- [OK] 不同视频之间互不影响 max|Δ|=0.00e+00
- [OK] adapter 参数梯度存在且有限 36/36 个张量
- [OK] 零初始化输出层有非零梯度（能学起来） 
- [OK] 损失有限 loss=1.0160
- [OK] 更新一步后输出变化（adapter 已离开恒等） max|Δ|=1.08e-01

**结论：通过**