"""Step 1: 数据加载、官方划分固化与 EDA。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# 以 src/ 的上一级为项目根，任何工作目录下运行都能找到数据
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "digits4000.mat"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.npz"

N_SAMPLES = 4000
N_PIXELS = 784
N_CLASSES = 10
N_TRIALS = 2
N_PER_TRIAL = N_SAMPLES // N_TRIALS


@dataclass(frozen=True)
class Trial:
    """一个 trial 的固定划分，索引均为 0-based；构造时即校验。"""

    tag: str
    train_idx: np.ndarray
    test_idx: np.ndarray

    def __post_init__(self):
        validate_split(self.train_idx, self.test_idx, self.tag)

    @property
    def n_train(self):
        return len(self.train_idx)

    @property
    def n_test(self):
        return len(self.test_idx)


def validate_split(train_idx, test_idx, tag="trial"):
    """硬约束：各 2000 个互不重复、不越界的索引，且两者恰好互补。"""
    for name, idx in (("train", train_idx), ("test", test_idx)):
        if len(idx) != N_PER_TRIAL:
            raise AssertionError(f"{tag}/{name} 应有 {N_PER_TRIAL} 个索引，实际 {len(idx)}")
        if len(np.unique(idx)) != len(idx):
            raise AssertionError(f"{tag}/{name} 存在重复索引")
        if idx.min() < 0 or idx.max() >= N_SAMPLES:
            raise AssertionError(f"{tag}/{name} 索引越界: [{idx.min()}, {idx.max()}]")
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError(f"{tag} 训练集与测试集存在重叠")
    if np.union1d(train_idx, test_idx).size != N_SAMPLES:
        raise AssertionError(f"{tag} 训练+测试没有覆盖全部 {N_SAMPLES} 个样本")


def load_raw_mat(path=DATA_PATH):
    """读取 .mat 原始字典；后续需要别的内容（如官方索引）复用这一份。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")
    return loadmat(path)


def load_digits(path=DATA_PATH):
    """返回 X (4000, 784) float64 与 y (4000,) int64；像素保持 [0, 255] 原始尺度。"""
    mat = load_raw_mat(path)

    X = np.asarray(mat["digits_vec"], dtype=np.float64)  # .mat 中存为 (784, 4000)
    if X.shape == (N_PIXELS, N_SAMPLES):
        X = X.T
    y = np.asarray(mat["digits_labels"], dtype=np.int64).ravel()  # .mat 中存为 (1, 4000)

    if X.shape != (N_SAMPLES, N_PIXELS):
        raise ValueError(f"X 形状异常: {X.shape}，期望 ({N_SAMPLES}, {N_PIXELS})")
    if y.shape != (N_SAMPLES,):
        raise ValueError(f"y 形状异常: {y.shape}，期望 ({N_SAMPLES},)")
    if y.min() != 0 or y.max() != N_CLASSES - 1:
        raise ValueError(f"标签范围异常: [{y.min()}, {y.max()}]，期望 [0, {N_CLASSES - 1}]")

    return X, y


def make_splits(path=DATA_PATH):
    """读取官方 trainset/testset（2x2000，1-based，每行一个 trial），转为 0-based。"""
    mat = load_raw_mat(path)
    raw_train = np.asarray(mat["trainset"])
    raw_test = np.asarray(mat["testset"])

    if raw_train.shape != (N_TRIALS, N_PER_TRIAL):
        raise ValueError(f"trainset 形状异常: {raw_train.shape}，期望 ({N_TRIALS}, {N_PER_TRIAL})")

    splits = [
        Trial(tag=f"trial{t}",
              train_idx=np.sort(raw_train[t].astype(np.int64) - 1),
              test_idx=np.sort(raw_test[t].astype(np.int64) - 1))
        for t in range(N_TRIALS)
    ]

    # 该数据集的设计：两个 trial 互为镜像（trial0 的测试集就是 trial1 的训练集）
    if not np.array_equal(splits[0].train_idx, splits[1].test_idx):
        raise AssertionError("trainset/testset 不是互补的两折设计，请检查数据来源")

    return splits


def save_splits(splits, path=SPLITS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for s in splits:
        payload[f"{s.tag}_train"] = s.train_idx
        payload[f"{s.tag}_test"] = s.test_idx
    np.savez_compressed(path, **payload)


def load_splits(path=SPLITS_PATH, rebuild=False):
    """优先读缓存 splits.npz；缺失或要求重建时从 .mat 重新生成并落盘。"""
    path = Path(path)
    if rebuild or not path.exists():
        splits = make_splits()
        save_splits(splits, path)
        return splits

    cached = np.load(path)
    # Trial 构造时会重新跑一遍校验，缓存文件被改坏也能立刻发现
    return [
        Trial(tag=f"trial{t}",
              train_idx=cached[f"trial{t}_train"].astype(np.int64),
              test_idx=cached[f"trial{t}_test"].astype(np.int64))
        for t in range(N_TRIALS)
    ]


PREPROCESS_KINDS = ("raw", "unit", "std")


def _to_unit(X):
    return X / 255.0


def build_preprocessor(kind="raw", pca_dim=None, seed=0):
    """构建**未 fit** 的预处理 Pipeline，由 CV / 最终评估在各自训练数据上 fit。

    特征变换 kind 与降维 pca_dim 是两个独立维度，可自由组合：
        raw  - 原始像素 [0, 255]
        unit - 缩放到 [0, 1]
        std  - 标准化（尺度无关，故无需先除以 255；132 个常量列会变为全 0）
    pca_dim: 在特征变换之后再降维，None 表示不降维。
    """
    steps = []
    if kind == "unit":
        steps.append(("unit", FunctionTransformer(_to_unit)))
    elif kind == "std":
        steps.append(("scaler", StandardScaler()))
    elif kind != "raw":
        raise ValueError(f"未知预处理类型: {kind}，可选 {PREPROCESS_KINDS}")

    if pca_dim is not None:
        steps.append(("pca", PCA(n_components=pca_dim, random_state=seed)))

    if not steps:  # raw 且不降维：显式放一个恒等变换，调用方不必判空
        steps.append(("identity", FunctionTransformer()))

    return Pipeline(steps)


def describe(X, y, splits, pca_dims=(50, 100)):
    """打印数据概况；PCA 只在 trial0 训练集上拟合，避免把测试信息带进描述。"""
    print("\n--- 数据概况 ---")
    print(f"X: {X.shape} {X.dtype} | y: {y.shape} | 类别数: {N_CLASSES}")
    print(f"像素范围: [{X.min():.0f}, {X.max():.0f}] | 取值个数: {np.unique(X).size}")
    print(f"每类样本数: {np.bincount(y, minlength=N_CLASSES).tolist()}")

    col_min, col_max = X.min(axis=0), X.max(axis=0)
    const_cols = np.flatnonzero(col_max == col_min)
    const_zero = int(np.sum(col_max[const_cols] == 0))
    print(f"常量像素列: {const_cols.size} / {N_PIXELS}（其中全 0 列 {const_zero}）")

    print("\n--- 划分情况 ---")
    for s in splits:
        tr = np.bincount(y[s.train_idx], minlength=N_CLASSES)
        te = np.bincount(y[s.test_idx], minlength=N_CLASSES)
        print(f"{s.tag}: train {s.n_train} (每类 {tr.min()}~{tr.max()}) | "
              f"test {s.n_test} (每类 {te.min()}~{te.max()})")

    n_components = max(pca_dims)
    pca = PCA(n_components=n_components, random_state=0).fit(X[splits[0].train_idx])
    ratios = np.cumsum(pca.explained_variance_ratio_)
    print("\n--- PCA 累计解释方差比（trial0 训练集拟合，仅描述用）---")
    for d in pca_dims:
        print(f"{d} 维: {ratios[d - 1]:.4f}")
