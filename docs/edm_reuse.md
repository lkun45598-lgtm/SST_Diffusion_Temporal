# EDM 复用与改造清单

来源：`https://github.com/NVlabs/edm`，clone 在 `third_party/edm`，commit
`008a4e5316c8e3bfe61a62f874bddba254295afb`（2024-03-16，"Fix a DDP consistency issue
with PyTorch 2.1"）。许可证 `LICENSE.txt`：**CC BY-NC-SA 4.0（非商业、署名、相同方式共享）**。
本项目所有派生代码继承该许可。

原则：`third_party/edm` 保持只读快照，改动全部在本项目 `training/` 与 `scripts/` 里，
通过 import 或拷贝-修改的方式落地，便于对照原始实现。

## A. 直接复用（不改，import 或原样拷贝）

| 文件 | 用途 | 备注 |
|---|---|---|
| `torch_utils/misc.py` | `EasyDict`、`construct_class_by_name`、`format_time`、GPU 信息 | 直接 import |
| `torch_utils/persistence.py` | `pickle_safe`、checkpoint 反序列化 | 直接 import |
| `torch_utils/distributed.py` | `init()`、`distributed` 上下文、all-reduce | 多卡时用 |
| `torch_utils/training_stats.py` | 训练日志/曲线 | 直接 import |
| `training/networks.py` 的 `SongUNet` | 空间骨干（DDPM++/NCSN++） | 第一版骨干，不换 |
| `training/loss.py` 的 `EDMLoss` | EDM 噪声采样与加权损失 | 公式不改（P_mean/P_std 只调数值） |
| `training/augment.py` | 可选增强 | SST 默认关（翻转/旋转会破坏地理方向语义，需专项确认） |
| `training/dataset.py` | 只作接口参考 | 换成 SST patch dataset |
| `generate.py` 中的 Heun 采样 | 采样器实现参考 | 保留 Heun + EDM preconditioning |

EDM 核心公式（不改）：

```
c_skip = σd²/(σ²+σd²)   c_out = σ·σd/√(σ²+σd²)   c_in = 1/√(σ²+σd²)
c_noise = ln(σ)/4
D(x;σ) = c_skip·x + c_out·F(c_in·x, c_noise)
L = λ(σ)·||D(x+σn;σ) − x||² ,  λ(σ) = (σ²+σd²)/(σ·σd)²
σ 采样 ln σ ~ N(P_mean, P_std²)，训练 σ_max 截断，采样用 σ_min..σ_max 的 rho 序列
```

## B. 必须修改的地方

1. `SongUNet` 输入通道：图像 RGB(3) → SST 1 通道；条件通道 3（`y·V`、`V`、`E`）。
   条件只拼在输入，**不得进入 `c_skip`/`c_out` 的输出预条件**。
2. `training_loop.py`：保留分布式/EMA/日志骨架，替换数据循环与损失（新增小波损失项）。
3. `train.py`：改成配置驱动，`stage ∈ {nscs, llc, jaxa}`。
4. `dataset_tool.py`：不使用（SST 数据源不是图像目录）。

## C. 需要新增

| 文件 | 内容 |
|---|---|
| `training/conditioning.py` | E/V/M 语义、条件通道构造、缺失值处理 |
| `training/sstdata.py` | NSCS/LLC/JAXA 读取、区域裁剪、归一化、patch 与 11 帧窗口 |
| `training/cloudmask.py` | 人工遮挡生成（云团形状，匹配 JAXA 洞形态） |
| `training/temporal.py` | 零初始化 TemporalConv1d Adapter、ON/OFF |
| `training/frequency.py` | Haar DWT 分解/重构、Module A/B |
| `training/wavelet.py` | 小波监督损失（含系数级有效掩码） |
| `training/plotstyle.py` | 场图样式（照抄旧仓库 `SST_Diffusion/code/plotstyle.py` 并核对规范） |
| `scripts/check_*.py` | 环境/数据/Baseline/模块的 Check |

## D. 明确不用

- 不使用 `training/dataset.py` 的 `ImageFolderDataset`。
- 不使用无条件模型路径、不使用 `ImageNet` 类别条件。
- 不引入 `dnnlib`（除 `misc` 依赖外不需要）。
- 不把 EDM 的 augmentation（随机旋转/翻转）直接用于 SST。

## E. 旧仓库可参考但不复制的实现

`/data1/user/lz/SST_Diffusion/code/`：`edm.py`（E/V/H 掩码目标、per-sample 可见均值归一化、
Heun 采样）、`ufno.py`（U 形 FNO，本项目第一版不用）、`evalutil.py`（PSD/梯度指标）、
`plotstyle.py`（场图样式）。这些是上一课题的 U-FNO 路线，结构思想可借鉴，代码按需重写。
