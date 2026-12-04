# MEEMD 二维空间滤波与热带气旋分类

中文 | [English](README_EN.md)

基于 Python 的**多维集合经验模态分解（MEEMD）滤波库**与**热带气旋生成环流型自动分类工具**。

本项目为以下 *Journal of Geophysical Research: Atmospheres* 论文所提出研究方法的开源 Python 实现：

> **Tan, J.-L., Liu, Y., Wu, S., & Qiu, X. (2026).** Reexamine the large-scale flow pattern associated with tropical cyclogenesis using multi-dimensional ensemble empirical mode decomposition. *Journal of Geophysical Research: Atmospheres*, 131, e2026JD046551. https://doi.org/10.1029/2026JD046551

---

## 项目架构

项目采用两层解耦设计，分为通用二维网格滤波层与台风分类应用层：

```text
meemd_filtering_tc_classification/
├── meemd_tc/
│   ├── fixed_sift.py        # 固定筛分 EMD 内核（三对角 not-a-knot 三次样条 + Numba 多线程加速）
│   ├── decomposition.py     # 一维 CEEMD、二维纬度→经度串联分解与二维尺度重组
│   ├── selection.py         # 背景场尺度选取（显式编号 / 二维 FFT 物理波长能量占比）
│   ├── api.py               # 通用二维数组滤波入口 filter_field
│   ├── field_cli.py         # 通用滤波命令行 meemd-filter
│   ├── data.py              # ERA 风格 NetCDF、生成记录与 IBTrACS 路径读取适配器
│   ├── classification.py    # 五类生成环流型（SL/CR/EW/PTC/GY）特征识别、评分与全局归一化
│   ├── pipeline.py          # 案例批处理、SHA-256 签名缓存与防混用汇总流水线
│   └── cli.py               # 台风分类命令行 meemd-tc
├── examples/
│   ├── demo_tc_filtering_and_classification.py   # 端到端滤波、分类与出图演示脚本
│   ├── data/2023_06_KHANUN_case.npz              # 2023 年台风 KHANUN 示例空间场与路径数据
│   └── outputs/                                  # 演示脚本生成的滤波缓存、分类 JSON 与示例图
├── pyproject.toml           # 打包配置与命令行入口注册
└── requirements.txt         # 核心运行依赖
```

---

## 核心功能与分解后端说明

### 1. 基于开源 EMD 库的 CEEMD 适配与双后端对比

本项目在开源库 [`EMD-signal` (`PyEMD`)](https://github.com/laszukdawid/PyEMD) 基础上完成了**互补配对噪声集合经验模态分解（CEEMD）**适配：对每组白噪声构造等幅反号的正负扰动样本（$x + n$ 与 $x - n$），分别分解后对全部 `2 × pairs` 次结果求集合平均，从而抑制模态混叠并保证各分量与余项之和精确重构原始场。二维 MEEMD 通过依次沿纬度方向、经度方向串联一维 CEEMD 并按最小分量索引重组尺度实现。

为了兼顾经典 MEEMD 数值行为与开源 `PyEMD` 对照分析，项目内置两种底层 EMD 求解后端（通过 `Config(backend=...)` 或 `--backend` 切换）：

| 特性 | `fixed_sift`（**默认，推荐**） | `pyemd`（保留原始 `PyEMD` 分解） |
|---|---|---|
| 底层求解器 | 独立实现的固定筛分三对角三次样条内核 | 直接调用 `PyEMD.EMD` 公开接口 |
| 边界包络处理 | 纳入两端点并按近端极值斜率约束，构造 not-a-knot 三次样条 | 镜像极值延拓（`nbsym=2`）三次样条 |
| 停止规则与列数 | 固定完成请求的筛分次数与 IMF 级数，不提前停止 | 局部极值不足时提前停止，缺失 IMF 列补零（余项仍在末列） |
| 振幅预处理 | 原始振幅直接分解 | 减均值并除以样本标准差归一化后分解 |
| 并行与加速 | **支持 Numba 多线程 JIT 批处理**（未安装时自动回退 SciPy） | 基于 `ProcessPoolExecutor` 多进程并行 |
| 适用场景 | 论文方法复现、大批量高分辨率空间场滤波 | 与标准 `PyEMD` 行为对比验证 |

### 2. Numba 多线程加速建议与实测耗时对比

**强烈建议在使用默认 `fixed_sift` 后端时安装并启用 `numba` 多线程加速。** 单个 `200×100` 空间场在 `pairs=200` 下需执行数千万次一维样条插值，启用 Numba 后可将耗时压缩两个数量级，且与纯 SciPy 实现保持高度一致（大尺度背景场空间相关系数 `> 0.99994`，单核与多核逐位一致）：

| 运行方式（`200×100` 网格，`pairs=200`） | 单场滤波耗时（`u` / `v` / `slp`） | 三场滤波合计 | 加速比 |
|---|---:|---:|---:|
| 未启用 Numba（纯 SciPy + 28 进程） | `255–263 s` | `~778 s`（约 13 分钟） | 1× |
| **启用 Numba（24 线程 JIT 批处理）** | **`1.37–1.45 s`**（首次含 JIT `~4.5 s`） | **`~4.2 s`**（冷启动 `~7.4 s`） | **~180×** |

### 3. 背景场选取与台风分类

- **背景场尺度选取（`select_background` / `scale_spectrum`）**：支持显式 1-based 尺度编号叠加（`indices`，如论文中的 `4,5,6`），也支持按二维 FFT 功率谱的长波能量占比自动筛选（`wavelength`）。
- **热带气旋生成环流型分类（`classify_case` / `normalize_scores`）**：基于滤波后大尺度 850 hPa 风场与海平面气压（SLP）背景场，识别 **SL**（切变线）、**CR**（汇合区）、**EW**（东风波）、**PTC**（已有热带气旋）与 **GY**（季风涡旋）五类流型；按样本批次最大值归一化，全零归为第 6 类（`UCF / unclassified`）。
- **批处理与缓存汇总（`meemd-tc`）**：支持单案例、整年及多年批处理、SHA-256 校验断点复用，以及全时段和 6–10 月主台风季分类汇总。

---

## 与论文 MATLAB 计算结果的说明与全量对比

论文（Tan et al., 2026）中的实际研究计算最初基于 **MATLAB** 环境完成。本开源项目为独立的纯 Python 重构实现：

- **台风分类算法保持一致**：输入相同的大尺度背景场时，Python 与 MATLAB 的 SL、CR、EW、GY 原始得分逐位一致（`gy_scale=0.85`，对应滤波后阈值 $V_{\min}=6.8\text{ m/s}$；PTC 仅因二维三次样条边界实现存在轻微差异）。
- **空间滤波结果高度一致**：因 Python（PCG64）与 MATLAB 的默认随机数序列不同及三次样条舍入误差，滤波后的大尺度场存在极微小数值差异，仅在极少数双流型近乎平分或陡斜切变线临界个例上会引起类别切换。

在论文全部 **1981–2023 年 43 年、共 1,101 个热带气旋个例**（`90–189.5°E`、`−5.5–44.0°N`、`pairs=200`、尺度 4–6）上全量重跑，与原 MATLAB 结果的对比如下：

1. **大尺度背景场一致性（1,099 个非跳过有效场）**

| 物理量（尺度 4–6 合成背景场） | 平均相关系数 ($r$) | 最小相关系数 | 平均 RMSE | 平均 $\text{RMSE}/\sigma$ |
|---|---:|---:|---:|---:|
| **850 hPa 纬向风 `u`** | `0.99973` | `0.99873` | `0.129 m/s` | `0.0226` |
| **850 hPa 经向风 `v`** | `0.99933` | `0.99660` | `0.115 m/s` | `0.0355` |
| **海平面气压 `slp`** | `0.99986` | `0.99882` | `0.074 hPa` | `0.0158` |

2. **台风生成环流型分类一致性（全年一致率 `97.00%`；6–10 月主台风季一致率 `95.45%`）**

| 数据集与口径 | 样本数 | SL | CR | EW | PTC | GY | UCF |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1981–2023 全年（原 MATLAB / 论文 Table 1）** | 1101 | 610 (55.4%) | 215 (19.5%) | 117 (10.6%) | 54 (4.9%) | 55 (5.0%) | 50 (4.5%) |
| **1981–2023 全年（本 Python 重构）** | 1101 | 609 (55.3%) | 213 (19.3%) | 127 (11.5%) | 53 (4.8%) | 51 (4.6%) | 48 (4.4%) |
| **1981–2023 JJASO（原 MATLAB / 论文 Table 1）** | 836 | 374 (44.7%) | 188 (22.5%) | 138 (16.5%) | 46 (5.5%) | 48 (5.7%) | 42 (5.0%) |
| **1981–2023 JJASO（本 Python 重构）** | 836 | 377 (45.1%) | 183 (21.9%) | 145 (17.3%) | 46 (5.5%) | 45 (5.4%) | 40 (4.8%) |

---

## 环境配置与使用方式

### 1. 使用 Conda 配置环境（推荐）

要求 Python >= 3.10，推荐使用 `conda` 创建独立环境并安装 `numba` 加速及绘图依赖：

```powershell
conda create -n meemd python=3.10 -y
conda activate meemd
conda install -c conda-forge numpy scipy h5py pyproj numba matplotlib cartopy -y
pip install -e ".[fast]"
```

> 若仅需核心数值滤波而不需要绘图或 Numba 加速，可只执行 `pip install -e .`（未安装 `numba` 时会自动回退至 SciPy 实现）。

### 2. 运行自带台风演示示例

项目自带 2023 年台风 KHANUN（卡努）空间场数据，可直接运行端到端滤波、分类与绘图演示：

```powershell
python examples/demo_tc_filtering_and_classification.py --pairs 200 --workers 24
# 仅复用已有滤波缓存重绘图像：
python examples/demo_tc_filtering_and_classification.py --pairs 200 --reuse-cache
```

示例输出（`examples/outputs/`）：

![MEEMD Filtering Comparison](examples/outputs/2023_06_KHANUN_filtering_comparison.png)
![TC Pattern Identification](examples/outputs/2023_06_KHANUN_classification.png)

### 3. 通用二维场滤波（Python API / CLI）

输入二维数组形状为 `(经度点数, 纬度点数)`，经纬度为一维等间距数组：

```python
from meemd_tc import Config, ScaleSelection, filter_field

result = filter_field(
    field, longitude, latitude,
    config=Config(pairs=200, backend="fixed_sift"),  # 可选 backend="pyemd"
    selection=ScaleSelection(mode="wavelength", min_wavelength_km=1000, min_long_energy_fraction=0.5),
    workers=16,
)
background = result["background"]
```

命令行（输入 `.npz` 须含 `field`、`longitude`、`latitude`）：

```powershell
meemd-filter --input field.npz --output filtered.npz --min-wavelength-km 1000 --min-long-fraction 0.5 --pairs 200 --workers 16
# 或指定尺度编号：--scales 4,5,6
```

**滤波函数主要可选项（`Config` / `ScaleSelection` / `filter_field` 及对应 CLI 参数）：**

| Python 参数 | CLI 参数 | 默认值 | 说明 |
|---|---|---|---|
| `Config(backend=...)` | `--backend` | `"fixed_sift"` | EMD 后端：`"fixed_sift"`（默认）或 `"pyemd"` |
| `Config(pairs=...)` | `--pairs` | `200` | 配对正负白噪声组数（共执行 `2 × pairs` 次分解） |
| `Config(noise_std=...)` | `--noise-std` | `0.2` | 叠加白噪声标准差与原始剖面标准差之比 |
| `Config(sift_iterations=...)` | `--sift-iterations` | `10` | 每个 IMF 的筛分迭代次数 |
| `Config(seed=...)` | `--seed` | `173` | 私有 PCG64 随机数种子（不影响全局 RNG） |
| `Config(latitude_imfs=..., longitude_imfs=...)` | `--latitude-imfs`, `--longitude-imfs` | `None` | 两方向请求的 IMF 级数；不指定时按 `floor(log2(点数)) - 1` 计算 |
| `filter_field(..., workers=...)` | `--workers` | `1`（`meemd-tc` 为 `8`） | 并行线程/进程数（`fixed_sift` + Numba 下为多线程，建议设为 16–24） |
| `ScaleSelection(mode="indices", indices=...)` | `--scales` | `(4, 5, 6)` | 按 1-based 重组尺度编号叠加合成背景场 |
| `ScaleSelection(mode="wavelength", min_wavelength_km=..., min_long_energy_fraction=...)` | `--min-wavelength-km`, `--min-long-fraction` | `None`, `0.5` | 按二维 FFT 长波波长阈值（km）与能量占比自动选尺度 |

### 4. 热带气旋批处理分类（`meemd-tc`）

850 hPa 风场（`u`、`v`）与海平面气压（`msl`）均取台风生成前 **72 h 与 66 h 平均**，IBTrACS 已有气旋候选取生成前 **69 h**：

```powershell
# 单案例或多年批处理（去掉 --case-index 处理整年，加 --end-year 处理多年）
meemd-tc --tc-root E:\TC_data --ibtracs D:\data\IBTrACS.WP.v04r01.nc `
  --genesis-root D:\data\genesis --output .\outputs `
  --start-year 2023 --case-index 6 --pairs 200 --workers 16 --aggregate

# 仅对已完成目录汇总
meemd-tc --output .\outputs --aggregate-only
```

可用 `--lon-min`、`--lon-max`、`--lat-min`、`--lat-max`、`--stride` 自定义区域和网格步长，用 `--scales` 或 `--min-wavelength-km` 指定背景场选取策略。

---

## 注意事项

- **网格与输入约束**：二维场必须为有限实数（不含 `NaN` / `Inf` / 复数），经纬度各自为等间距一维数组且每维至少 **4 个格点**；不支持非均匀网格与跨经度跳变（跨 180°/0° 经线前须统一为单调坐标）。
- **尺度编号与物理波长**：改变区域或分辨率后，同一尺度编号对应的物理波长会变化；请求超出可用尺度的编号会直接报错。`wavelength` 模式采用平均纬度投影的二维 FFT 近似，建议结合输出中的 `scale_spectrum` 核验阈值。
- **分类器网格要求**：`meemd-tc` 的五类评分算法要求输入网格**经度递增、纬度递减且经纬分辨率一致**，并覆盖足够范围以容纳环流与 PTC 路径。
- **缓存与汇总保护**：仅更改尺度选取条件时，`meemd-tc` 自动复用已保存的分解张量；更改区域、步长或分解参数须使用新输出目录。汇总会拒绝混合不同参数或区域的案例。
- **数据与许可**：项目除单案例演示文件外不附带再分析或 IBTrACS 原始数据；`PyEMD-LICENSE.txt` 为依赖库许可证副本。

---

## 引用

如果本项目或相关方法对你的研究有所帮助，请引用：

```bibtex
@article{Tan2026MEEMD,
  author  = {Tan, Jin-Lin and Liu, Yan and Wu, Shenglan and Qiu, Xin},
  title   = {Reexamine the Large-Scale Flow Pattern Associated With Tropical Cyclogenesis Using Multi-Dimensional Ensemble Empirical Mode Decomposition},
  journal = {Journal of Geophysical Research: Atmospheres},
  volume  = {131},
  pages   = {e2026JD046551},
  year    = {2026},
  doi     = {10.1029/2026JD046551}
}
```
