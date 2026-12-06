"""Step 3+: 分类器实现与注册表，统一 fit/predict 接口。

所有模型都遵循 sklearn 风格（fit 返回 self），并由 runner 通过"工厂"调用，
保证每个折、每次评估都是全新实例，不会残留上一次的拟合状态。
"""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

_REGISTRY = {}


def register(name):
    """把一个模型类登记到注册表，便于按名字构造。"""

    def decorator(cls):
        if name in _REGISTRY:
            raise KeyError(f"模型名重复注册: {name}")
        _REGISTRY[name] = cls
        return cls

    return decorator


def available():
    return sorted(_REGISTRY)


def build(name, **kwargs):
    """按注册名构造模型实例，供 runner 的工厂参数使用。"""
    if name not in _REGISTRY:
        raise KeyError(f"未注册的模型: {name}，可选 {available()}")
    return _REGISTRY[name](**kwargs)


class Classifier(ABC):
    """所有分类器的公共接口。"""

    name = "classifier"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Classifier":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...


class BayesClassifier(Classifier):
    """需要输出后验概率的生成式分类器（NB、Gaussian BDR）的公共接口。"""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...


@register("1nn")
class KNN1(Classifier):
    """1-NN + 欧氏距离基线：包一层 sklearn，接入统一接口与注册表。"""

    name = "1nn"

    def __init__(self, n_jobs: int = -1):
        self.n_jobs = n_jobs
        self._clf = KNeighborsClassifier(n_neighbors=1, metric="euclidean", n_jobs=n_jobs)

    def fit(self, X, y):
        self._clf.fit(X, y)
        return self

    def predict(self, X):
        return self._clf.predict(X)


@register("nb")
class NaiveBayesBDR(BayesClassifier):
    """对角协方差高斯 BDR（朴素贝叶斯）。

    每个类只估计 784 个独立方差，参数总量 O(C*d)，是生成式模型里最省样本的。
    priors: None 用训练集类频率（MLE）；"uniform" 用等先验。
    var_smoothing: 相对最大方差的正则项，必须 > 0——本数据有 132 个常量像素列，
        方差为 0 会让高斯似然除零。
    """

    name = "nb"

    def __init__(self, priors=None, var_smoothing=1e-9):
        self.priors = priors
        self.var_smoothing = var_smoothing
        self._clf = GaussianNB(priors=priors, var_smoothing=var_smoothing)

    def fit(self, X, y):
        self._clf.fit(X, y)
        return self

    def predict(self, X):
        return self._clf.predict(X)

    def predict_proba(self, X):
        return self._clf.predict_proba(X)


@register("fisher")
class FisherDiscriminant(Classifier):
    """多分类 Fisher 判别（手写）：Sw/Sb 广义特征值 → 至多 C-1 维 → 最近类均值。

    数值实现要点（与 Mb = pinv(Sw) @ Sb 再 eigh 的常见写法不同）：

    1. Mb 一般**不是对称矩阵**，对它用 np.linalg.eigh 只读一个三角，得到的是
       错的特征对。正确解法是解广义对称-定问题 Sb w = λ Sw w。
    2. Sw 在本数据上奇异（132 个常量列使其秩 <= 652），不能直接求逆或分解。
       这里先对 Sw 做 SVD 白化、丢弃近零方向得到 T（满足 T^T Sw T = I），
       再对 S = T^T Sb T 做标准对称特征分解，W = T V。
    3. 该构造保证 W 的每列满足 w^T Sw w = 1；因此投影空间里的欧氏距离
       恰好对应共享协方差下的 Bayes 判别函数，最近类均值(NCM)是最优决策。
    """

    name = "fisher"

    def __init__(self, n_components=9, tol=1e-8):
        self.n_components = n_components
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_features = X.shape[1]

        mean_all = X.mean(axis=0)
        Sw = np.zeros((n_features, n_features))
        Sb = np.zeros((n_features, n_features))
        for c in self.classes_:
            Xc = X[y == c]
            D = Xc - Xc.mean(axis=0)
            Sw += D.T @ D
            diff = (Xc.mean(axis=0) - mean_all).reshape(-1, 1)
            Sb += len(Xc) * (diff @ diff.T)

        # 1) 白化 Sw，丢弃数值上为零的方向（常量列导致 Sw 奇异）
        U, s, _ = np.linalg.svd(Sw, full_matrices=False)
        keep = s > s.max() * self.tol
        T = U[:, keep] / np.sqrt(s[keep])

        # 2) 白化空间中的对称特征分解；Sb 秩 <= C-1，故只有 C-1 个非零特征值
        S = T.T @ Sb @ T
        S = 0.5 * (S + S.T)
        eigvals, eigvecs = np.linalg.eigh(S)  # 升序
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]

        # 3) 取前 min(n_components, C-1) 个方向
        k = min(self.n_components, eigvecs.shape[1])
        self.W_ = T @ eigvecs[:, :k]
        self.eigvals_ = eigvals
        self.n_components_ = k

        self.class_means_ = np.stack(
            [(X[y == c] @ self.W_).mean(axis=0) for c in self.classes_]
        )
        return self

    def predict(self, X):
        proj = np.asarray(X, dtype=np.float64) @ self.W_
        dists = ((proj[:, None, :] - self.class_means_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(dists, axis=1)]


@register("gbdr")
class GaussianBDR(BayesClassifier):
    """全协方差多元高斯 BDR：每个类估自己的 d×d 协方差，判别函数是二次的。

    每类参数约 d(d+1)/2 个，必须有 n_c >> d，否则样本协方差不可逆；
    因此一律配合 PCA 降维，并用 shrinkage 压住小特征值。

    shrinkage 采用"向球形相对收缩"：
        cov <- (1 - a) * cov_c + a * (tr(cov_c) / d) * I
    而不是 cov_c + lambda*I。原因：原始像素/主成分之间量纲差异极大
    （像素方差可达 1e4，尾部主成分方差不到 1），绝对量级的 lambda
    对低方差维度几乎不起作用、对高方差维度又过度正则，a 的取值无法跨
    预处理方式比较；相对收缩让 a ∈ [0,1) 有统一含义（"多少比例向等方差靠拢"）。
    """

    name = "gbdr"

    def __init__(self, shrinkage=0.01, priors=None):
        self.shrinkage = shrinkage
        self.priors = priors

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if not 0.0 <= self.shrinkage < 1.0:
            raise ValueError("shrinkage 必须在 [0, 1) 内")

        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        self.means_, self.covs_, self.log_dets_ = {}, {}, {}

        counts = []
        eye = np.eye(n_features)
        for c in self.classes_:
            Xc = X[y == c]
            counts.append(len(Xc))
            mean_c = Xc.mean(axis=0)
            D = Xc - mean_c
            cov_c = D.T @ D / max(len(Xc) - 1, 1)
            cov_c = ((1.0 - self.shrinkage) * cov_c
                     + self.shrinkage * (np.trace(cov_c) / n_features) * eye)

            self.means_[c] = mean_c
            self.covs_[c] = cov_c
            self.log_dets_[c] = np.linalg.slogdet(cov_c)[1]

        if self.priors == "uniform":
            self.priors_ = np.full(len(self.classes_), 1.0 / len(self.classes_))
        else:
            self.priors_ = np.asarray(counts, dtype=np.float64) / n_samples
        return self

    def decision_function(self, X):
        """每类的对数后验（差一个公共常数）：log pi_c - 0.5 log|Cov_c| - 0.5 Mahalanobis^2。"""
        X = np.asarray(X, dtype=np.float64)
        scores = np.empty((X.shape[0], len(self.classes_)))
        for i, c in enumerate(self.classes_):
            diff = X - self.means_[c]
            solved = np.linalg.solve(self.covs_[c], diff.T).T
            maha = np.einsum("ij,ij->i", diff, solved)
            scores[:, i] = (np.log(self.priors_[i])
                            - 0.5 * self.log_dets_[c]
                            - 0.5 * maha)
        return scores

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        scores -= scores.max(axis=1, keepdims=True)
        proba = np.exp(scores)
        return proba / proba.sum(axis=1, keepdims=True)
