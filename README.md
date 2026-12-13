# 深度学习基础算法实现与实验分析

用 PyTorch 从零实现并对比两类最基础的监督学习模型：**线性回归**（回归任务）与 **softmax 回归**（多分类任务）。项目重点不在刷精度，而在于把"算法内部的每一步"写清楚、把"超参数为什么这样影响结果"用实验量出来。

- **不依赖高层封装**：softmax、交叉熵、准确率、小批量 SGD 全部手写，不使用 `nn.Module` / autograd 的高层 API
- **实验可对照**：手写实现与 `nn.Linear` 实现放在同一数据集上对齐，用手写版精度反向验证实现正确性
- **结论有数据**：每个超参数结论都对应一组控制变量实验，而非经验之谈

## 环境

```bash
pip install -r requirements.txt
```

实测环境：Python 3.10 ~ 3.13 + PyTorch CPU 版（无 GPU 亦可完整跑通，两个实验合计约 3 分钟）。

## 目录结构

```
.
├── linear-regression/          # 实验一：线性回归多模型对比
│   ├── linear_regression_experiment.py    # 一键复现全部 5 组实验
│   ├── linear_regression_experiment.ipynb # 同逻辑的 Notebook 版，可分单元运行
│   ├── Advertising.csv                    # 数据集（200 样本）
│   ├── results_summary.csv                # 指标汇总
│   ├── coeffs_summary.csv                 # 系数汇总（原始量纲）
│   └── figures/                           # 4 张结果图
└── softmax-regression/         # 实验二：softmax 回归从零实现与超参分析
    ├── fmnist_utils.py         # 公共数据加载（供三个脚本复用）
    ├── softmax_scratch.py      # 任务1：手写 softmax / 交叉熵 / SGD
    ├── data_loading_perf.py    # 任务2：数据读取性能基准
    ├── softmax_pytorch.py      # 任务3：高层 API 实现 + 超参扫描
    ├── experiment_log.txt      # 原始运行日志
    └── figures/                # 5 张对比图
```

数据集（Fashion-MNIST，约 84MB）首次运行由 `torchvision` 自动下载到 `data/`，不纳入版本管理。

---

## 实验一：线性回归多模型对比

**数据集**：Advertising（ISL 经典公开集），200 条样本，`TV / radio / newspaper`（广告投入，千美元）→ `sales`（销量，千件）。

**方法**：统一的 `LinearRegressor` 模块，通过 `reg_type` 与 `loss_type` 参数切换模型，避免五份重复代码。

| # | 模型 | 正则化 | 损失 |
|---|---|---|---|
| 1 | 一元线性回归 `sales ~ TV` | 无 | MSE |
| 2 | 多元 OLS `sales ~ TV+radio+newspaper` | 无 | MSE |
| 3 | 岭回归 Ridge | L2, λ=0.1 | MSE |
| 4 | LASSO | L1, λ=0.01 | MSE |
| 5 | 多元 OLS | 无 | MAE |

**测试集结果**（80/20 划分，seed=42）：

| 模型 | MSE | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|---|
| 一元线性回归 (TV) | 11.992 | 3.463 | 2.837 | 0.571 |
| **多元 OLS** | 3.905 | **1.976** | 1.325 | **0.860** |
| 岭回归 (Ridge) | 4.072 | 2.018 | 1.321 | 0.854 |
| LASSO (L1) | 3.899 | 1.974 | 1.323 | 0.860 |
| 多元 OLS (MAE 损失) | 3.964 | 1.991 | **1.263** | 0.858 |

**拟合系数**（已反标准化回原始量纲，可直接解释业务含义）：

| 模型 | intercept | TV | radio | newspaper |
|---|---|---|---|---|
| 一元 | 7.0834 | 0.0474 | — | — |
| OLS | 3.1018 | 0.0456 | 0.1907 | -0.0066 |
| Ridge | 3.9625 | 0.0415 | 0.1719 | -0.0009 |
| LASSO | 3.1116 | 0.0455 | 0.1902 | -0.0062 |

**结论**：

1. 引入 radio/newspaper 两个特征后 R² 从 0.571 提升到 0.860，RMSE 下降 42.9%，说明 TV 单变量存在明显欠拟合。
2. radio 系数（0.19）约为 TV（0.046）的 4 倍，是该数据集上更有效的投放渠道；newspaper 系数为负且量级极小，属于噪声特征。
3. 在低噪声、小样本（200 条）数据上，L2/L1 正则对预测精度没有提升（Ridge 略降 0.006），其主要价值是**稳定系数**：Ridge 把 newspaper 从 -0.0066 收缩到 -0.0009，LASSO 更直接地压向 0，体现特征选择倾向。
4. MAE 损失取得五组中最低的 MAE（1.263），验证其对离群点更鲁棒；代价是 MSE/RMSE 略升，说明指标选择取决于业务更在意"平均误差"还是"大误差惩罚"。

![一元回归拟合](linear-regression/figures/fig1_univariate_fit.png)
![各模型性能对比](linear-regression/figures/fig4_performance.png)

```bash
cd linear-regression && python linear_regression_experiment.py
```

---

## 实验二：softmax 回归从零实现与超参分析

**数据集**：Fashion-MNIST，60,000 训练 / 10,000 测试，28×28 灰度图展平为 784 维，10 类。

### 任务 1：不调用高层 API 的实现

手写 `softmax`（数值稳定写法）、`cross_entropy`、`accuracy`、`sgd` 与整模型评估。训练 10 轮（batch_size=256, lr=0.1, CPU）：

| 指标 | 数值 |
|---|---|
| 最终测试准确率 | **83.1%** |
| 总训练耗时 | 28.5s（CPU） |
| 训练损失 | 0.786 → 0.448 |
| 参数量 | 7,850（784×10 + 10） |
| 单轮计算量 | ≈ 9.4×10⁸ 次乘加 |

框架实现（`nn.Linear` + `CrossEntropyLoss` + `SGD`）在相同配置下为 **83.4%**，两者差距 <0.3pt，反向验证了手写实现的正确性。

![从零实现训练曲线](softmax-regression/figures/softmax_scratch_curve.png)

### 任务 2：数据读取性能基准

测量方式：先热身一轮（触发磁盘读取与解码缓存），再精确计时一轮完整遍历。

| batch_size | 批次数 | 单轮遍历耗时 |
|---|---|---|
| 1 | 60,000 | 3.628s |
| 16 | 3,750 | 1.955s |
| 64 | 938 | 1.854s |
| 256 | 235 | 1.749s |
| **1024** | 59 | **1.739s** |
| 4096 | 15 | 1.784s |

`num_workers` 对比（batch_size=256）：

| num_workers | 耗时 |
|---|---|
| 0 | 1.782s |
| 2 | 6.477s |
| 4 | 6.270s |

**结论**：读取耗时主要由**批次数**决定——batch_size 从 1 增至 1024，批次数下降 1000 倍，耗时降低 52%，收益在 256 之后基本饱和。而 `num_workers=2/4` 反而慢约 3.5 倍：Windows 默认 `spawn` 启动方式下，未设 `persistent_workers=True` 时每轮迭代都要重建工作进程，而 Fashion-MNIST 单图解码极快，进程创建开销远超并行收益。该现象说明"多进程预读取"并非普适优化，需结合数据规模与平台实测。

![数据读取性能](softmax-regression/figures/data_loading_perf.png)

### 任务 3：超参数影响（控制变量法）

| 变量 | 取值 | 最终测试准确率 |
|---|---|---|
| batch_size | 64 / 256 / 1024 | 83.7% / 83.4% / 81.5% |
| epoch | 5 / 10 / 20 | 82.5% / 82.9% / 83.9% |
| learning rate | 0.01 / 0.1 / 0.5 | 79.6% / 83.0% / 80.6% |

**结论**：

1. **学习率最敏感**，0.01 收敛不足（79.6%）、0.5 更新方差大且不稳定（多次运行在 0.806~0.835 波动）、0.1 为最佳平衡点。
2. **epoch 收益递减**，5→10 轮提升 0.4pt，10→20 轮仅 1.0pt，继续增加轮数应配合早停与验证集。
3. batch_size 在合理范围内对最终精度影响有限，但过大（1024）会使每轮参数更新次数减少，轻微拉低精度。

![batch_size 影响](softmax-regression/figures/pytorch_bs.png)
![学习率影响](softmax-regression/figures/pytorch_lr.png)

```bash
cd softmax-regression
python softmax_scratch.py       # 任务1
python data_loading_perf.py     # 任务2
python softmax_pytorch.py       # 任务3
```

---

## 实现中的几个关键点

**1. 数值稳定的 softmax**
直接 `exp(o)` 在 logits 较大时会溢出为 `inf`。实现中先减去每行最大值再归一化：

```python
X_exp = torch.exp(X - X.max(dim=1, keepdim=True)[0])
return X_exp / X_exp.sum(dim=1, keepdim=True)
```

数学上等价（分子分母同乘 `exp(-max)`），但数值安全。

**2. 手写 SGD 的梯度缩放**
手写实现的 loss 是整批 `sum()`，而框架的 `CrossEntropyLoss` 默认取 `mean`。因此手写优化器更新时必须除以 `batch_size`：

```python
param -= lr * param.grad / batch_size
```

否则等效学习率会随 batch 大小漂移，这也是手写版能与框架版精度对齐的关键。

**3. 标准化训练 + 系数反标准化**
模型在 Z-score 标准化后的特征上训练以保证收敛，但标准化后的系数无法解释业务含义。通过 `β_原始 = w / σ`、`b_原始 = b - Σ(w·μ/σ)` 反变换还原，才能得出"radio 每增加 1 千美元带来 0.19 千件销量"这类可直接使用的结论。

**4. 正则项不惩罚偏置**
`L2`/`L1` 惩罚只作用于 `weight`，不包含 `bias`——惩罚偏置会强行把拟合平移量压向 0，破坏模型对目标均值的拟合。

**5. Windows 多进程的数据加载约束**
`num_workers>0` 时子进程会重新执行模块顶层代码，若把数据加载逻辑写在顶层会导致递归派生进程。因此 `fmnist_utils.py` 只保留函数定义，无任何顶层执行语句。

## 说明

- 本项目为课程《深度学习理论与实践》的实验整理，代码以清晰、可复现为目标，未做工程化封装。
- 已知限制：softmax 相关脚本**尚未固定随机种子**，多次运行的指标会有小幅波动（约 ±1pt）；线性回归脚本已设 `seed=42`。
- 后续计划：补单元测试（数值稳定性、手写实现与框架实现对齐、指标计算校验）、用 K 折交叉验证替代单次划分、对正则系数 λ 做网格搜索。
