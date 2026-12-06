"""CS5487 课程项目入口：python main.py --stage eda"""

import argparse
import time

from src import data, runner


def run_eda(_args):
    X, y = data.load_digits()
    splits = data.load_splits()
    print(f"数据文件: {data.DATA_PATH}")
    print(f"划分缓存: {data.SPLITS_PATH}")
    data.describe(X, y, splits)


def run_smoke(_args):
    """管线自检：临时用 sklearn 的 1-NN 打通 预处理 → CV → 测试集 全流程。

    第三步会用 models.py 里的 1-NN 替换这里的临时工厂。
    """
    from sklearn.neighbors import KNeighborsClassifier

    def knn1():
        return KNeighborsClassifier(n_neighbors=1)

    X, y = data.load_digits()
    trial = data.load_splits()[0]
    X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]

    print("\n--- 训练集 5 折 CV（trial0）---")
    for kind in data.PREPROCESS_KINDS:
        mean, std = runner.cross_validate(knn1, {"kind": kind}, X_tr, y_tr)
        print(f"  1-NN + {kind:<4s} CV acc = {mean:.4f} ± {std:.4f}")

    print("\n--- trial0 测试集（raw 特征，不写入 results.csv）---")
    runner.run_final(knn1, {"kind": "raw"}, X, y, trial, method="1nn-smoke", save=False)


STAGES = {"eda": run_eda, "smoke": run_smoke}


def main():
    parser = argparse.ArgumentParser(description="Handwritten digit classification")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--rebuild-splits", action="store_true",
                        help="忽略缓存，从 .mat 重新生成 data/splits.npz")
    args = parser.parse_args()

    if args.rebuild_splits:
        data.load_splits(rebuild=True)

    start = time.perf_counter()
    print(f"[stage] {args.stage}")
    STAGES[args.stage](args)
    print(f"[done] {args.stage} 用时 {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
