"""手写数字分类基准测试入口：python main.py --stage <eda|smoke|baseline|nb_fisher|advanced|sweep|report>"""

import argparse
import time
from functools import partial

import numpy as np

from src import data, models, plots, runner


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


NB_PREPS = ({"kind": "raw"}, {"kind": "std"},
            {"kind": "raw", "pca_dim": 50}, {"kind": "raw", "pca_dim": 100})
NB_SMOOTHING_GRID = tuple({"var_smoothing": v}
                          for v in (1e-9, 1e-5, 1e-3, 1e-2, 1e-1, 1.0))
GBDR_PCA_DIMS = (50, 75, 100)
GBDR_SHRINKAGE_GRID = tuple({"shrinkage": s}
                            for s in (1e-3, 1e-2, 5e-2, 1e-1, 3e-1, 5e-1))


def _factory(name, hyper):
    """返回模型工厂；每次调用都新建实例，避免跨折状态与闭包迟到绑定。"""
    return lambda: models.build(name, **hyper)


def _select_and_run(name, pre_cfg, grid, X, y, trial, rows):
    """训练集内 CV 选超参 → 全量训练集重训 → 测试集只评估一次。"""
    X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]
    best_hyper, best_cv, table = runner.select_hyper(
        lambda hyper: _factory(name, hyper), pre_cfg, X_tr, y_tr, grid,
    )

    for res in table:
        tag = runner.predictor_tag(name, pre_cfg, res["hyper"])
        print(f"    {trial.tag} | {tag:<42s} CV = {res['cv_mean']:.4f} ± {res['cv_std']:.4f}")
    print(f"    -> 选中 {best_hyper}")

    row, _ = runner.run_final(
        _factory(name, best_hyper), pre_cfg, X, y, trial, method=name,
        hyper=best_hyper, extra={"cv_mean": round(best_cv, 4)},
    )
    rows.append(row)


def diagnose_full_dim(X, y):
    """784 维全协方差为什么不可用：秩亏 + 实例化后崩溃。"""
    trial = data.load_splits()[0]
    X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]
    n_c = int(np.bincount(y_tr).min())
    cov0 = np.cov(X_tr[y_tr == y_tr.min()].T)
    print(f"  单类样本数 n_c = {n_c} | 该类 784 维样本协方差的秩 = "
          f"{int(np.linalg.matrix_rank(cov0))} / 784")

    clf = models.build("gbdr", shrinkage=0.0).fit(X_tr, y_tr)
    try:
        clf.predict(X[trial.test_idx][:10])
        print("  shrinkage=0 竟然没报错，说明数值上偶然可解，结论仍需靠秩判断")
    except np.linalg.LinAlgError as err:
        print(f"  shrinkage=0：fit 能跑完，predict 崩溃 -> LinAlgError: {err}")

    for s in (0.1, 0.5):
        clf = models.build("gbdr", shrinkage=s).fit(X_tr, y_tr)
        acc = float((clf.predict(X[trial.test_idx]) == y[trial.test_idx]).mean())
        print(f"  shrinkage={s}：不再崩溃，但 784 维准确率只有 {acc:.4f}")


def run_advanced(_args):
    """第五步：全协方差 BDR（PCA + shrinkage）、NB 合法调参、784 维诊断。"""
    X, y = data.load_digits()
    rows = []

    print("\n--- 任务 A: NB 的 var_smoothing 在训练集内用 CV 选 ---")
    for trial in data.load_splits():
        for pre_cfg in NB_PREPS:
            _select_and_run("nb", pre_cfg, NB_SMOOTHING_GRID, X, y, trial, rows)

    print("\n--- 任务 B: PCA + 全协方差 GBDR，CV 选 shrinkage ---")
    for trial in data.load_splits():
        for dim in GBDR_PCA_DIMS:
            _select_and_run("gbdr", {"kind": "raw", "pca_dim": dim},
                            GBDR_SHRINKAGE_GRID, X, y, trial, rows)

    print("\n--- 任务 C: 784 维全协方差的诊断 ---")
    diagnose_full_dim(X, y)

    runner.summarize(rows)


SWEEP_NB_PREPS = ({"kind": "raw"}, {"kind": "raw", "pca_dim": 100})
SWEEP_NB_GRID = tuple({"var_smoothing": v}
                      for v in (1e-9, 1e-5, 1e-3, 1e-2, 1e-1, 1.0))
SWEEP_PCA_DIMS = (20, 30, 50, 75, 100, 150, 200)
SWEEP_SHRINKAGE = tuple({"shrinkage": s}
                        for s in (1e-3, 1e-2, 5e-2, 1e-1, 3e-1, 5e-1))


def run_sweep(_args):
    """第七步：参数敏感性网格，写入 results/sweep.csv（不影响主结果表）。"""
    X, y = data.load_digits()
    rows = []

    for trial in data.load_splits():
        X_tr, y_tr = X[trial.train_idx], y[trial.train_idx]

        for pre_cfg in SWEEP_NB_PREPS:
            table = runner.cross_validate_grid(
                lambda hyper: _factory("nb", hyper), pre_cfg, X_tr, y_tr, SWEEP_NB_GRID)
            for res in table:
                rows.append({"model": "nb", "kind": pre_cfg["kind"],
                             "pca_dim": pre_cfg.get("pca_dim", 0),
                             "param": "var_smoothing",
                             "value": res["hyper"]["var_smoothing"],
                             "trial": trial.tag,
                             "cv_mean": round(res["cv_mean"], 4),
                             "cv_std": round(res["cv_std"], 4)})
            print(f"  {trial.tag} | nb   pca={pre_cfg.get('pca_dim', 0):<4d} 完成 {len(table)} 组")

        for dim in SWEEP_PCA_DIMS:
            pre_cfg = {"kind": "raw", "pca_dim": dim}
            table = runner.cross_validate_grid(
                lambda hyper: _factory("gbdr", hyper), pre_cfg, X_tr, y_tr, SWEEP_SHRINKAGE)
            for res in table:
                rows.append({"model": "gbdr", "kind": "raw",
                             "pca_dim": dim,
                             "param": "shrinkage",
                             "value": res["hyper"]["shrinkage"],
                             "trial": trial.tag,
                             "cv_mean": round(res["cv_mean"], 4),
                             "cv_std": round(res["cv_std"], 4)})
            best = max(table, key=lambda row: row["cv_mean"])
            print(f"  {trial.tag} | gbdr pca{dim:<4d} 最优 shrinkage="
                  f"{best['hyper']['shrinkage']} CV={best['cv_mean']:.4f}")

    path = runner.save_sweep(rows)
    print(f"\n参数网格已写入 {path}（{len(rows)} 行）")


def run_report(_args):
    """第六步：汇总 results.csv 并输出报告用图表（不重训任何模型）。"""
    X, y = data.load_digits()
    df = plots.load_results()
    summary = plots.summary_table(df)

    print("\n" + plots.markdown_table(summary))
    plots.SUMMARY_PATH.write_text(plots.markdown_table(summary) + "\n", encoding="utf-8")
    print(f"\n汇总表已写入 {plots.SUMMARY_PATH}")

    for path in plots.make_figures(X, y, df, summary):
        print(f"图表已保存 {path}")


STAGES = {"eda": run_eda, "smoke": run_smoke, "baseline": run_baseline,
          "nb_fisher": run_nb_fisher, "advanced": run_advanced,
          "sweep": run_sweep, "report": run_report}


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
