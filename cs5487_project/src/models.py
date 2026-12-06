"""Step 3+: 分类器实现与注册表，统一 fit/predict 接口。

所有模型都遵循 sklearn 风格（fit 返回 self），并由 runner 通过"工厂"调用，
保证每个折、每次评估都是全新实例，不会残留上一次的拟合状态。
"""

from abc import ABC, abstractmethod

import numpy as np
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
