# PhysRes-ST-DiT v5.4

[回到仓库首页](../README.md) · [模型](models/) · [验证](validation/) · [CPU 测试](../tests/physres/)

本目录包含物理条件背景场、时空残差扩散、统计集合基线和开发集验证代码。可以单独调用模型，也可以从已有预测开始评分。仓库未提供预训练权重、原始观测、气象场、外部基线的训练程序或服务器上的数据准备流程。

## 从合成数据开始

在仓库根目录执行。建议 Python 3.11+，使用支持 C++17 的 GCC 或 Clang。Windows 可使用 MinGW-w64。编译器默认为 `c++`，也可用环境变量 `CXX` 指向编译器可执行文件。

```bash
python -m pip install -r physres/requirements.txt
python -m unittest discover -s tests/physres -v
python -m physres.validation --help
```

以下示例展示 M1 与 M2 如何从同一个背景场产生集合。两个时次属于同一块，M2 的随机状态在块内连续传递。示例中的尺度与相关参数仅用于检查接口。

```python
import torch
from physres.models.gaussian import members

frames = [(torch.full((32, 48), 26.0), torch.full((32, 48), 0.5)) for _ in range(2)]
m1 = torch.stack(list(members(frames, block=0)))
m2 = torch.stack(list(members(frames, block=0, length=3.0, ar1=0.8)))
assert m1.shape == m2.shape == (2, 8, 32, 48)
```

这段代码生成的维度为 `[时间, 成员, 行, 列]`。保存验证数组时，使用 `m2[:, :, wet].transpose(1, 2).contiguous().numpy()` 得到 `[时间, 海格, 成员]`，其中 `wet` 是同一网格上的布尔海域掩码。

## 模型与输入

| 标识 | 实现 | 作用 |
| --- | --- | --- |
| M0 / M1 | [spatial.py](models/spatial.py) | `PhysSpatial("A")` 关闭气象输入，`PhysSpatial("B")` 保留气象输入。网络输出温度距平和正尺度。 |
| M1 / M2 | [gaussian.py](models/gaussian.py) | 共享 M1 均值和标准差。M1 独立采样，M2 在空间高斯协方差上叠加时间 AR(1)。 |
| M2+ | [kernel.py](validation/kernel.py) | 拟合两套空间尺度和时间相关系数，按固定种子生成八条独立轨迹。 |
| M3 / M4 | [dit.py](models/dit.py) | M3 移除时间注意力。M4 使用 M0 背景，关闭气象强迫，保留时间编码。 |
| M5a / M5b | [dit.py](models/dit.py) · [conditioning.py](models/conditioning.py) | 网络结构相同。M5a 在无标签且无观测处用零残差构造加噪输入，M5b 在该位置使用训练时提供的自填补残差。推理时需要各自的权重。 |

**背景场。** 原生网格为 `[701,951]`。`spatial.frame` 接收 `[116,H,W]` 的逐时气候距平和可见布尔掩码、`[H,W]` 海域掩码，以及 `[H*W,8]` 几何特征和 `[H*W,11]` 气象特征。时间索引按 [query.AGES](models/query.py) 排列，从当前小时至过去 71 小时逐小时采样，之后从 72 至 330 小时每 6 小时采样。历史不足时将对应掩码置假。`yx, inputs = frame(...)` 的结果交给 `model(wet, yx, inputs)`。`combine` 加回气候场，并把不同种子的均值差异纳入方差。

**气象与可见观测。** `weather_tokens(hours, h)` 需要从当前时刻向过去排列的 `[48,4,65,85]` 强迫场，通道依次为东西风、南北风、短波和长波辐射。`h` 为 UTC 纪元小时。海格按 `np.flatnonzero(wet)` 顺序排列。`previous_observation` 只使用人工遮挡后仍可见的质量 4、5 观测更新历史，0 表示不可见。训练标签独立传给 `Grid.target`。

**扩散窗口。** `Grid` 需要残差尺度、海域掩码、五个气候谐波系数场、气候距平尺度、水深和海岸距离。`Grid.condition((y, q, code, state, background, phi, met))` 接收下表中的张量。M4 需同时传入 M0 背景、对应尺度并设置 `weather=False`。

| 张量 | 单窗口形状 | 内容 |
| --- | --- | --- |
| `y, q` | 各 `[6,N]` | 可见温度与遮挡后的质量码，N 为海格数 |
| `code, state` | `[6,N]`、`[6,2,N]` | 上次观测年龄编码、残差和距离，由 `previous_observation` 生成 |
| `background` | `[6,2,N]` | 所选背景的均值与标准差 |
| `phi` | `[6,5]` | `basis` 对每帧 UTC 日期求值后转为 float32 |
| `met` | `[6,13,88,120]` | 11 个气象特征与 2 个本地时刻特征 |

`Grid.condition` 返回条件和均值，可直接按时间顺序提供给 `dit.roll`。每个开发块共 266 小时，前 72 小时作为历史，随后 48 个六帧窗口按四小时步长滚动，首窗前两帧不计分。每个窗口用 24 步 Heun 采样，最后一步使用 Euler 更新。质量 5 观测在末步精确保留，质量 4 只在噪声水平大于 0.35 时约束。切换块或成员时重新调用 `roll`。原生分辨率采样需要适合密集注意力的显存，CUDA 路径使用 BF16 和 Flash Attention。CPU 测试用小数组检查算子，用 PyTorch meta 张量检查整网形状。

## 面板数据格式

完整验证使用四块已对齐的预测。每块包含 192 个计分小时，起始时刻依次落在 2023-07、2023-10、2024-01、2024-03，整块须在该月内并覆盖 9 个 UTC+8 日期。训练统计范围为 2019-01 至 2023-07 之前。程序在打开数组前检查日期声明。输入提供者仍需核实每个文件的来源、时间、预测成员顺序和供体掩码，确保训练与验证隔离。

```text
panels/
  statistics.json
  wet.npy
  b0/
    truth.npy  quality.npy  support.npy
    M0.npy     mu.npy       sd.npy
    M1.npy     M2.npy       M3.npy       M4.npy
    M5a.npy    M5b.npy      DIRECT_past-Fair.npy
  b1/  b2/  b3/     # 与 b0 同构
```

| 输入 | 类型与形状 | 约束 |
| --- | --- | --- |
| `wet.npy` | bool，`[701,951]` | 四块共享同一海域和行优先索引 |
| `truth.npy` | float32，`[192,N]` | 仅人工隐藏且有参考观测的位置保留 SST，其余填 NaN |
| `quality.npy` | uint8，`[192,N]` | 遮挡后 0、4、5，所有计分位置必须为 0 |
| `M0.npy, mu.npy, sd.npy` | float32，`[192,N]` | M0 均值、M1 均值与标准差，计分点的标准差须为正 |
| 七个集合文件 | float32，`[192,N,8]` | 完整海域的八成员 SST，时间上保持成员编号。M2+ 由程序生成。 |
| `support.npy` | NumPy 结构数组，`[L]` | L 等于 `np.isfinite(truth).sum()`，按时间、海格索引升序排列 |

`support.npy` 的字段类型在 [prepare.SUPPORT](validation/prepare.py) 中定义，可用 `np.empty(L, dtype=list(SUPPORT.items()))` 分配。分组和协变量必须从同一遮挡方案、背景和气象场构建。

- `day` 为从 0 开始的 UTC+8 日期编号。`age` 是距最近一次可见观测的小时数，上限 336。`deep` 等价于 `age > 12`。
- `bits` 从低位起依次表示全部计分点、sun6、sun12、dim6、wind12、night 六组。`state` 的 0、1、2、3 分别代表其他、强日照弱风、强风、夜间。`near` 表示四格半径内有上一小时缺测而当前重新可见的观测。
- `grad` 为 M1 背景梯度大小（°C/km）。`dist` 为到可见观测的格点距离经 `log1p(distance)/7` 变换的值。`wind` 为风速，`tr` 为短波透射率，`heat` 为含当前小时的最近 12 个逐小时短波值之和。

`statistics.json` 包含以下字段，所有拟合值需按各自的数据范围预先计算。

| 字段 | 含义 |
| --- | --- |
| `train_start`、`train_end_exclusive` | 字符串 `2019-01`、`2023-07` |
| `starts` | 四个完整的 UTC 计分起始时刻，格式为 `YYYY-MM-DDTHH`，按块编号排列 |
| `length`、`ar1`、`tau90_C_km` | 训练期 M2 空间长度（格点）、一小时相关系数与锋面梯度阈值 |
| `empirical`、`counts` | 两个 7 × 8 数组，分别为训练期标准化 M1 残差的相关系数和有效对数。行对应 0、1、2、3、6、12、24 小时，列对应 0、1、2、4、8、16、32、64 格。 |
| `thresholds` | 键 `"1"`、`"3"`、`"6"`、`"12"` 分别映射到该小时差的训练期 `q10`、`q90` 和 `median_abs` |
| `legacy` | 按外折顺序存放四个旧校准对象，各含 `tag="M5b"`、其他三块编号 `train`、振幅 `a` 和正尺度 `b`。仅用于旧校准对照。 |

## 运行验证

完整计算会生成原生网格索引、八成员轨迹、逐日统计及多组校准中间量。建议先用合成测试验证环境，再准备足够的本地存储。仅提供训练统计与面板即可运行 CPU 验证，无需加载神经网络。输出目录须为输入目录之外的新路径。保留 Python 断言，先使用单进程评估内存开销。

```bash
python -m physres.validation --input panels --output outputs/verification-01 --workers 1
```

[入口程序](validation/__main__.py) 将计算中间量写入 `work/`，检查记录写入 `receipts/`，主要表格和比较结果写入 `results/`。各阶段按顺序执行。

| 输出 | 解释 |
| --- | --- |
| `A0_*`、`A1_*` | 同一支持集上的结构指标、解析高斯得分、经验集合得分和有限成员校正。校正只适用于独立抽取的成员。 |
| `A2_*`、`A3_*`、`A4_*` | ECC 排序归因、随机相位对照、分温变情景评分。ECC 逐点边际相同，区别只来自成员排列。 |
| `B1_*`、`B2_*` | 在其他三块上拟合的残差融合、内部留块预测，以及用训练期统计拟合的双尺度核。 |
| `B3_*` | 联合概率评分、可靠性、误差风险和覆盖率。U6m 与 U7 具有相同均值和协方差，可检验非高斯形状的贡献。 |
| `step2_gate.json` | M5a 相对 M5b 的确定性、ECC-Q 和联合 UQ 三个方向，正值表示有利于 M5a。`all_three_positive` 只检验三个点估计的方向。 |

[配对统计](validation/daily.py) 在各开发块内按 UTC+8 日期共同重抽样 4,000 次，报告 2.5% 和 97.5% 分位数。[比较程序](validation/comparison.py) 把逐点、温变、日间升温、区域均温和锋面五类指标等权汇总到每个联合概率方案，再对 U7 和 U8+ 取平均。开发块比较仅用于诊断，无法替代独立观测或留出期验证。程序到此结束，不会触发额外推理或训练。
