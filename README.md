# 手写数字分类：经典机器学习基准（Classical ML Benchmark）

用 4,000 张手写数字图像（MNIST 子集），把四类经典分类器放在**同一条评估流水线**上做严格对比：
1-NN、朴素贝叶斯 BDR、Fisher 线性判别、以及 PCA + 相对收缩的全协方差高斯 BDR。
Fisher 的白化求解与全协方差估计均为纯 NumPy 实现；所有超参数只在训练集内用 5 折分层交叉验证选定，测试集只被评估一次。

`Python 3.13` · `NumPy` `SciPy` `scikit-learn` `Matplotlib` `pandas` · 全部实验在笔记本 CPU 上约 1 分钟跑完

---

## 🚀 核心亮点

- **95.07% 测试准确率**：PCA(75) + 相对收缩的全协方差 BDR，比 1-NN 基线（91.60%）高 **3.48 个百分点**，两次独立划分上排名完全一致。
- **零测试集泄漏**：PCA 维度、NB 的 `var_smoothing`、收缩系数 α 全部在训练折内用 5 折分层 CV 选出；预处理器在每个 fold 内重新 `fit`。
- **手写 Fisher，用白化代替伪逆**：对类内散度矩阵 $S_w$ 做薄 SVD，$T=U\Lambda^{-1/2}$，再解对称特征问题，既处理了 $\mathrm{rank}(S_b)\le C-1=9$ 的结构上限，也避开了直接求伪逆时的噪声放大。
- **相对收缩而非绝对 ridge**：$\Sigma_c(\alpha)=(1-\alpha)\hat\Sigma_c+\alpha\,\frac{\mathrm{tr}\hat\Sigma_c}{d}I$。PCA 谱跨好几个数量级时，绝对 ridge 的 λ 在不同基下不可比，而 α 始终表示"被当作各向同性的方差比例"。
- **把失败模式变成可测量的结论**：784 维全协方差下每类协方差的秩只有 199/784 —— α=0 时 `fit` 能跑完、`predict` 抛 `LinAlgError`；α=0.1 虽然可逆，准确率也只有 92.85%，比 75 维低 2 个百分点。**可逆 ≠ 充分**。
- **工程化**：模型注册表 + 预处理器工厂，按 `--stage` 分步执行；每次评估都落盘到 `results.csv`，图表与汇总表可一键再生。

---

## 📊 实验结果

两个官方 trial（各 2,000 训练 / 2,000 测试，互为补集），指标为两个 trial 的测试准确率均值 ± 标准差：

| # | 方法 | 特征 | 测试准确率 | macro F1 | 相对 1-NN |
| :-- | :--- | :--- | :--- | :--- | :--- |
| 1 | **PCA(75) + 收缩全协方差 BDR** | raw → PCA 75 | **0.9507 ± 0.0032** | 0.9507 | **+3.48 pt** |
| 2 | PCA(50) + 收缩全协方差 BDR | raw → PCA 50 | 0.9492 ± 0.0039 | 0.9492 | +3.33 pt |
| 3 | PCA(100) + 收缩全协方差 BDR | raw → PCA 100 | 0.9470 ± 0.0049 | 0.9470 | +3.10 pt |
| 4 | **1-NN（基线）** | raw | **0.9160 ± 0.0035** | 0.9155 | — |
| 5 | NB BDR | raw → PCA 50 | 0.8678 ± 0.0060 | 0.8682 | −4.82 pt |
| 6 | NB BDR | raw → PCA 100 | 0.8635 ± 0.0000 | 0.8640 | −5.25 pt |
| 7 | 1-NN | 标准化 | 0.8618 ± 0.0053 | 0.8607 | −5.42 pt |
| 8 | NB BDR（CV 调 λ） | raw | 0.8015 ± 0.0007 | 0.8009 | −11.45 pt |
| 9 | Fisher 判别（9 维） | raw | 0.7863 ± 0.0039 | 0.7848 | −12.97 pt |
| 10 | Fisher 判别（9 维） | 标准化 | 0.7820 ± 0.0035 | 0.7803 | −13.40 pt |
| 11 | NB BDR（CV 调 λ） | 标准化 | 0.7272 ± 0.0308 | 0.7243 | −18.87 pt |
| 12 | NB BDR（库默认） | raw | 0.5842 ± 0.0350 | 0.5672 | −33.17 pt |
| 13 | NB BDR（库默认） | 标准化 | 0.5650 ± 0.0346 | 0.5420 | −35.10 pt |

> 完整记录（含每个 trial 的 CV 均值、混淆矩阵、逐样本预测）由 `results.csv` 与 `results/predictions/*.npz` 保存，可事后复盘。

---

## 🔬 四个模型，和它们各自的失效原因

**1-NN（0.9160）** — 没有训练，纯像素空间欧氏距离。它复现了作业给出的 91.6% 参考值，可作为整条流水线的"正确性证书"。
值得注意：**标准化反而掉 5.42 点** —— 各像素的方差差异本身携带信息（笔画经过的像素方差大），强行抹平等于丢掉落墨量。

**朴素贝叶斯 BDR（0.5842 → 0.8015 → 0.8678）** — 对角协方差的高斯贝叶斯。库默认 `var_smoothing=1e-9` 时，背景像素方差近零，一个落墨像素就足以让整张图的似然被判死，准确率跌到 58%。把 λ 提到 0.1 恢复 80.15%；换到 PCA(50) 基上则恢复到 86.78%，而且**此时 λ 几乎无关**（原始像素上 λ 能造成 19 个百分点的摆动，PCA 后只有 0.5 点）。
结论：**病根在特征基，不在正则化系数。**

**Fisher 线性判别（0.7863）** — 优雅，但结构性受限。$S_b$ 的秩最多 $C-1=9$，广义特征问题只有 9 个非零特征值，这是数学事实而非调参选择；同时 $\mathrm{rank}(S_w)=614/784$，170 个类内零方差方向在特征问题开始前就被丢掉。九个数字装不下"一个数字长什么样"。
另外：如果让每个类保留自己的协方差，同一套线性代数立刻多出 **16.4 个百分点** —— 这正是 GBDR 的价值所在。

**PCA + 全协方差高斯 BDR（0.9507）** — 每类一个完整协方差，判别边界是二次的，因此能表达"这条对角线有墨 **且** 上方无墨"这种联合条件，而朴素贝叶斯只会说"这些像素各自有墨"。
代价是参数 $\frac{d(d+1)}{2}$：$d=75$ 时每类 28,500 个协方差元素，却只有 200 个样本 —— 所以必须两头压缩：先 PCA 降维（去掉噪声与背景方向），再相对收缩（把不可逆的协方差拉回正定）。

**误差分布佐证**：1-NN 共 173 个测试错误，集中在 4→9（25）、8→3（11）、5→3（11）；朴素贝叶斯 396 个，光 4→9 一对就占 66 个；PCA-GBDR 只剩 107 个，**任何一对混淆都不超过 5 个** —— 那个系统性盲区被消掉了。剩余错误基本是书写残缺或严重倾斜、标签本身对人类也有歧义的样本。

---

## 📐 参数敏感性

`--stage sweep` 跑了一个 108 点的网格（2 个 trial × [NB λ 6 档 × 2 种基 + GBDR 7 个维度 × 6 档 α]）：

- **λ（NB 方差下限）**：原始像素上 19 个百分点的摆动，PCA 基上只剩 0.5 点 —— 越"该调"的参数，往往说明模型越病态。
- **α（相对收缩）**：在所有维度上都是 0.1 附近的单一平滑最优；α 取小了代价远大于取大了。
- **k（PCA 维度）**：50–200 之间是平台，75 附近有峰值；低于 30 掉一个点，高于 100 没有收益。

---

## 🛡️ 实验协议

- **数据**：4,000 张 28×28 灰度图，展平成 784 维（[0,255]），10 类各 400 张；其中 132 维恒为零。
- **划分**：两个官方 trial，各 2,000 训练 / 2,000 测试，互为补集；同一书写者不会同时出现在两半。
- **模型选择**：5 折分层 CV（seed 0，所有配置共用同一组 fold），预处理器在每个 fold 内重新拟合。
- **测试集**：每个配置只评估一次；本研究没有任何决策基于测试准确率。
- **交叉验证实现**：`src/runner.py` 里的 CV 与最终评估共用同一套 Preprocessor/Classifier 接口，避免"评估时用了训练集统计量"的隐性泄漏。

---

## 📁 项目结构

```text
<repo root>
├── README.md
└── handwritten_digit_classification/
    ├── main.py                   # CLI 入口：--stage eda|smoke|baseline|nb_fisher|advanced|sweep|report
    ├── requirements.txt
    ├── src/
    │   ├── data.py               # 读 .mat、构造并校验两个 trial、预处理工厂（raw/unit/std/PCA）
    │   ├── models.py             # 注册表 + 1-NN / NB / 手写 Fisher / 全协方差 BDR（相对收缩）
    │   ├── runner.py             # 5 折 CV、超参选择、测试评估、results.csv 记录
    │   └── plots.py              # 汇总表 + 混淆矩阵 / 错误样本 / PCA 谱 / 参数曲线
    ├── data/
    │   └── raw/digits4000.mat    # 675 KB，随仓库提交，clone 后即可运行
    ├── results/                  # 生成：results.csv、summary.md、sweep.csv、predictions/*.npz
    └── figures/                  # 生成：6 张 png
```

> `materials/`（课程资料、报告与幻灯片）与 `report.md` 被 `.gitignore` 排除，故不在上图中 —— 本 README 即项目的公开说明。

---

## ⚙️ 快速开始

```bash
git clone <this-repo>
cd handwritten_digit_classification

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

各阶段彼此独立，产物写入 `results/` 与 `figures/`：

| Stage | 做什么 | 产物 |
| :--- | :--- | :--- |
| `eda` | 数据概况、类别分布、PCA 谱、trial 完整性校验 | `data/splits.npz` |
| `smoke` | 30 秒自检：注册表 → 预处理 → CV → 单次测试评估 | 仅终端输出 |
| `baseline` | 1-NN（raw / std）两个 trial | `results.csv` |
| `nb_fisher` | 对角协方差 NB BDR、手写 Fisher | `results.csv` |
| `advanced` | NB 的 λ 用 CV 选、GBDR 的 α 用 CV 选、784 维秩亏诊断 | `results.csv` |
| `sweep` | 108 点参数敏感性网格（不影响主结果表） | `results/sweep.csv` |
| `report` | 汇总表 + 全部图表（不重训模型） | `results/summary.md`、`figures/*.png` |

## 🔁 完整复现

```bash
cd handwritten_digit_classification
python main.py --stage eda
python main.py --stage baseline --fresh      # --fresh 清空上一轮 results.csv
python main.py --stage nb_fisher
python main.py --stage advanced
python main.py --stage sweep
python main.py --stage report                # 打印并写入汇总表，保存 6 张图
```

跑完后 `results/summary.md` 的第一行数据应为
`gbdr__raw__pca75 | 0.9507 ± 0.0032`，与上表第 1 行一致。
（`--rebuild-splits` 可忽略 `splits.npz` 缓存、直接从 `.mat` 重建划分。）

---

## 🧭 结论

1. **表达能力决定上限**：能把像素相关性表达出来的模型（全协方差 / 二次边界）比只能表达边际分布的模型高十几个百分点；Fisher 的 9 个方向是这条曲线上的一次刻意妥协。
2. **大部分准确率来自降方差，而不是加复杂度**：同一套二次判别式，784 维不可解、α 修好可解但只有 92.85%，PCA 到 75 维才到 95.07%。
3. **两个踩过的坑都是偏差-方差事实，不是实现 bug**：近零方差的贝叶斯否决、高维样本协方差的奇异 —— 一个用正则化修，一个只能靠降维修。

## 📚 参考

- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed. — 判别分析、高斯 BDR 与降维章节。
- Ledoit & Wolf (2004), *A well-conditioned estimator for large-dimensional covariance matrices*, JMVA — 收缩估计的原始思想。
- scikit-learn 文档：`GaussianNB`、`LinearDiscriminantAnalysis`、`QuadraticDiscriminantAnalysis`（本项目仅用它们做**交叉验证**，主体实现均为手写）。
- LeCun et al., *MNIST handwritten digit database* — 数据来源；本仓库使用的 `digits4000` 为课程提供的 4,000 张子集。

## 📄 说明

- 数据 `digits4000.mat` 为 MNIST 的 4,000 张子集（`digits4000`），随仓库提供，保证 clone 后可直接复现。
- 作者：Huang Minghui。
