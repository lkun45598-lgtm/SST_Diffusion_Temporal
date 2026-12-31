# SST Diffusion Temporal

用目标时刻和过去的卫星观测，重建南海北部逐小时海表温度（SST）。网格覆盖 104–123°E、15–29°N，分辨率为 0.02°，大小为 701 × 951。第 0 行在北，温度单位为 °C。

本仓库保留两条独立的研究路线。两者使用不同的条件、权重和评估面板，结果应在各自的协议内比较。

| 路线 | 主要问题 | 代码与文档 |
| --- | --- | --- |
| **PhysRes-ST-DiT v5.4** | 给定多尺度观测与气象强迫，残差扩散能否改善温度、温变和锋面概率估计？ | [模型、采样与输入格式](physres/README.md) · [验证程序](physres/validation/) |
| **LLC → JAXA 条件 EDM** | 用连续 12 小时观测重建最后一帧。比较 LLC 预训练与 JAXA 微调的效果。 | [原版训练、微调、测试与结果](docs/legacy_edm.md) · [数据协议](docs/data_protocol.md) |

## 快速检查 PhysRes

在仓库根目录使用 Python 3.11 或更新版本。推荐在独立虚拟环境中安装依赖。

```bash
python -m pip install -r physres/requirements.txt
python -m unittest discover -s tests/physres -v
python -m physres.validation --help
```

测试使用 CPU 和合成数组，无需卫星数据、预训练权重或 GPU。若系统提供支持 C++17 的 `c++`，测试会临时编译两个评分模块，验证混合分布得分、分位数、锋面概率和邻域评分。缺少编译器时会跳过对应测试。完整的面板验证需要编译器。

## PhysRes 如何工作

1. **估计背景温度与误差尺度。** [PhysSpatial](physres/models/spatial.py) 汇总多个时间尺度上的有效观测。M0 使用观测和几何信息，M1 加入风场与辐射特征，输出逐格点均值和标准差。
2. **构造可比的温度场集合。** [M1 与 M2](physres/models/gaussian.py) 共享逐点均值与标准差，分别采用独立噪声和时空相关噪声。[M2+](physres/validation/kernel.py) 增加长、短两套相关尺度，检验更强的统计模型能解释多少增益。
3. **生成条件残差。** [PhysRes-ST-DiT](physres/models/dit.py) 在背景场上生成残差。模型用两级 Haar 小波包编码高分辨率场，通过空间注意力和因果时间注意力处理六帧窗口。滚动采样保留前两帧，输出四个新时次。
4. **分别检验均值、依赖结构与联合不确定性。** [频带融合](physres/validation/residual_fusion.py) 检验温度误差，[ECC](physres/validation/ecc_attribution.py) 固定逐点分布后检验时空排序，[相关概率模型](physres/validation/uqcore.py) 检验温变、日间升温、区域均温和锋面事件。

## 怎样解读结果

PhysRes 当前公开的是模型、采样与开发集验证代码。四个开发块分别来自 2023 年 7 月、10 月和 2024 年 1 月、3 月。评分针对人工遮挡前有卫星观测的位置，无法直接说明天然云下的真实温度误差。确定性误差、成员排序和联合概率评分回答不同问题，单项改善不能证明其余两项也改善。

[旧版 EDM 的正式测试](docs/legacy_edm.md#正式-test-结果) 中，LLC 90k 到 JAXA 2048 EMA 的 Q5 人工遮挡 RMSE 从 0.843815 降至 0.658018 °C。相邻格点温差与逐小时温变仍有局限。这组数字只对应旧版实验。

## 发布范围

- 新版包含 [PhysRes 源码](physres/)、[合成测试](tests/physres/) 与 [面板字段说明](physres/README.md#面板数据格式)。复核实际预测需要另外准备输入、检查点或保存的预测集合。
- 根目录 `train.py`、`training/`、`jaxa_finetune/` 和 `requirements.txt` 沿用旧版 EDM 工作流。PhysRes 的网络训练调度、私有缓存构建和原始数据下载流程未包含在本版中。
- 仓库不分发原始观测、权重、实验缓存或未发表稿件。代码许可见 [LICENSE](LICENSE)。
