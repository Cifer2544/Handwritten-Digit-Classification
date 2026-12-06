"""CS5487 课程项目入口：python main.py --stage <eda|smoke|baseline|nb_fisher>"""

import argparse
import time
from functools import partial

from src import data, models, runner


def run_eda(_args):
    X, y = data.load_digits()
    splits = data.load_splits()
    print(f"数据文件: {data.DATA_PATH}")
    print(f"划分缓存: {data.SPLITS_PATH}")
    data.describe(X, y, splits)


def run_smoke(_args):
    """管线自检：用注册表的 1-NN 打通 预处理 → CV → 测试集，不写 results.csv。"""
    X, y = data.load_digits()
    trial = data.load_splits()[0]
    X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]
    make_model = partial(models.build, "1nn")

    print("\n--- 训练集 5 折 CV（trial0）---")
    for kind in data.PREPROCESS_KINDS:
        mean, std = runner.cross_validate(make_model, {"kind": kind}, X_tr, y_tr)
        print(f"  1-NN + {kind:<4s} CV acc = {mean:.4f} ± {std:.4f}")

    print("\n--- trial0 测试集（raw 特征，不写入 results.csv）---")
    runner.run_final(make_model, {"kind": "raw"}, X, y, trial, method="1nn-smoke", save=False)


PREPS = ({"kind": "raw"}, {"kind": "std"})


def _run_grid(method_names, pre_cfgs=PREPS, pca_dims=(None,), hyper_list=(None,)):
    """在 method × 超参 × 预处理 × pca 维度 × trial 的网格上跑 CV 与测试集评估。"""
    X, y = data.load_digits()
    rows = []

    for trial in data.load_splits():
        X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]
        for name in method_names:
            for hyper in hyper_list:
                make_model = partial(models.build, name, **(hyper or {}))
                for pre_cfg in pre_cfgs:
                    for dim in pca_dims:
                        cfg = {**pre_cfg, "pca_dim": dim}
                        cv_mean, cv_std = runner.cross_validate(make_model, cfg, X_tr, y_tr)
                        tag = runner.predictor_tag(name, cfg, hyper)
                        print(f"{trial.tag} | {tag:<32s} CV = {cv_mean:.4f} ± {cv_std:.4f}")
                        row, _ = runner.run_final(
                            make_model, cfg, X, y, trial, method=name, hyper=hyper,
                            extra={"cv_mean": round(cv_mean, 4), "cv_std": round(cv_std, 4)},
                        )
                        rows.append(row)

    runner.summarize(rows)


def run_baseline(_args):
    """第三步：1-NN 基线在两个官方 trial 上正式评估。"""
    _run_grid(["1nn"])


def run_nb_fisher(_args):
    """第四步：对角协方差 NB BDR 与手写 Fisher 判别（最近类均值决策）。"""
    _run_grid(["nb", "fisher"])


STAGES = {"eda": run_eda, "smoke": run_smoke, "baseline": run_baseline,
          "nb_fisher": run_nb_fisher}


def main():
    parser = argparse.ArgumentParser(description="Handwritten digit classification")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--rebuild-splits", action="store_true",
                        help="忽略缓存，从 .mat 重新生成 data/splits.npz")
    parser.add_argument("--fresh", action="store_true",
                        help="先清空 results.csv，保证本次实验的记录是干净的")
    args = parser.parse_args()

    if args.rebuild_splits:
        data.load_splits(rebuild=True)
    if args.fresh:
        runner.reset_results()

    start = time.perf_counter()
    print(f"[stage] {args.stage}")
    STAGES[args.stage](args)
    print(f"[done] {args.stage} 用时 {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
