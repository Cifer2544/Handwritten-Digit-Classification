"""Step 2: 交叉验证与最终评估的统一编排。"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from .data import N_CLASSES, PROJECT_ROOT, build_preprocessor

RESULTS_DIR = PROJECT_ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
CSV_PATH = RESULTS_DIR / "results.csv"
SWEEP_PATH = RESULTS_DIR / "sweep.csv"


def cross_validate(make_model, pre_cfg, X, y, n_splits=5, seed=0):
    """训练集内部 k 折分层交叉验证，返回验证准确率的 (mean, std)。

    make_model 是"返回新模型实例"的工厂；预处理器每折重新构建并在该折
    训练部分 fit，因此不存在跨折状态残留，也不会把验证折信息带进 fit。
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, va in skf.split(X, y):
        pre = build_preprocessor(**pre_cfg)
        X_tr = pre.fit_transform(X[tr])
        X_va = pre.transform(X[va])
        model = make_model().fit(X_tr, y[tr])
        accs.append(accuracy_score(y[va], model.predict(X_va)))
    accs = np.asarray(accs)
    return float(accs.mean()), float(accs.std())


def cross_validate_grid(make_model_of, pre_cfg, X, y, hyper_grid, n_splits=5, seed=0):
    """同一预处理下批量评估整组超参：每折只 fit 一次预处理器。

    make_model_of(hyper) 返回模型工厂。返回 [{hyper, cv_mean, cv_std}, ...]，
    顺序与 hyper_grid 一致；折划分与 cross_validate 完全相同，因此数值可复现。
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = [[] for _ in hyper_grid]

    for tr, va in skf.split(X, y):
        pre = build_preprocessor(**pre_cfg)
        X_tr = pre.fit_transform(X[tr])
        X_va = pre.transform(X[va])
        for i, hyper in enumerate(hyper_grid):
            model = make_model_of(dict(hyper or {}))().fit(X_tr, y[tr])
            accs[i].append(accuracy_score(y[va], model.predict(X_va)))

    table = []
    for hyper, acc in zip(hyper_grid, accs):
        acc = np.asarray(acc)
        table.append({"hyper": dict(hyper or {}),
                      "cv_mean": float(acc.mean()),
                      "cv_std": float(acc.std())})
    return table


def select_hyper(make_model_of, pre_cfg, X, y, hyper_grid, n_splits=5, seed=0):
    """在训练集内部按 CV 均值挑超参；返回 (最优 hyper, 最优 CV 均值, 全部结果)。

    make_model_of(hyper) 必须返回一个新的"模型工厂"，这样每个超参都能拿到
    全新实例，且不受闭包迟到绑定影响。测试集全程不参与，避免选参泄漏。
    """
    table = cross_validate_grid(make_model_of, pre_cfg, X, y, hyper_grid, n_splits, seed)
    best = max(table, key=lambda row: row["cv_mean"])
    return best["hyper"], best["cv_mean"], table


def evaluate(y_true, y_pred):
    """总体 acc、macro F1、混淆矩阵与每类 P/R/F1。"""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))),
        "report": report,
    }


def predictor_tag(method, pre_cfg, hyper=None):
    """结果表与文件名共用的标识，例如 nb__raw__var_smoothing=1e-09。

    hyper 会拼进标识，保证"同一模型不同超参数"是两条独立记录，
    否则调参时后一次运行会把前一次悄悄覆盖掉。
    """
    parts = [method, pre_cfg.get("kind", "raw")]
    if pre_cfg.get("pca_dim"):
        parts.append(f"pca{pre_cfg['pca_dim']}")
    for key, value in sorted((hyper or {}).items()):
        parts.append(f"{key}={value}")
    return "__".join(parts)


def run_final(make_model, pre_cfg, X, y, trial, method, hyper=None, extra=None, save=True):
    """在 trial 的全量训练集上 fit，测试集只 transform 并评估一次。

    hyper: 影响模型本身的超参数，会进入 method 标识与表格列。
    extra: 附加信息（如 cv_mean），只进入表格列。
    返回 (结果表行, 指标字典)；save=True 时落盘预测 npz 并写 csv。
    """
    pre = build_preprocessor(**pre_cfg)
    X_tr = pre.fit_transform(X[trial.train_idx])
    X_te = pre.transform(X[trial.test_idx])
    model = make_model().fit(X_tr, y[trial.train_idx])

    y_true = y[trial.test_idx]
    y_pred = model.predict(X_te)
    metrics = evaluate(y_true, y_pred)
    tag = predictor_tag(method, pre_cfg, hyper)

    row = {
        "method": tag,
        "group": predictor_tag(method, pre_cfg),
        "trial": trial.tag,
        "acc": round(metrics["acc"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        **(hyper or {}),
        **(extra or {}),
    }
    print(f"  {trial.tag} | {tag:<30s} acc={metrics['acc']:.4f} "
          f"macroF1={metrics['macro_f1']:.4f}")

    if save:
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PRED_DIR / f"{trial.tag}__{tag}.npz",
            y_true=y_true,
            y_pred=y_pred,
            test_idx=trial.test_idx.astype(np.int64),
        )
        append_row(row)

    return row, metrics


def append_row(row, path=CSV_PATH):
    """写入结果表；同一 (method, trial) 只保留最新一条，重跑不会产生重复行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        keep = (old["method"] != row["method"]) | (old["trial"] != row["trial"])
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False)


def reset_results():
    """清空 results.csv，避免重跑时同一方法出现两行。"""
    if CSV_PATH.exists():
        CSV_PATH.unlink()
        print(f"已清空 {CSV_PATH.name}")


def save_sweep(rows, path=SWEEP_PATH):
    """参数网格整体落盘（一次 sweep 覆盖整个文件，不做增量合并）。

    不要在这里用 float_format：var_smoothing 的 1e-9 会被四舍五入成 0.0000，
    参数网格就失真了。数值精度在各行构造时就已收敛到 4 位。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def load_sweep(path=SWEEP_PATH):
    return pd.read_csv(path) if path.exists() else None


def summarize(rows):
    """按方法族聚合多个 trial 的结果为 mean±std，便于直接进报告。

    聚合键用 group（模型+预处理+pca，不含超参），因为每个 trial 的 CV
    可能选出不同的最佳超参；若按完整 method 聚合，同一方法会被拆成多行。
    """
    df = pd.DataFrame(rows)
    key = "group" if "group" in df.columns else "method"
    agg = (df.groupby(key)["acc"]
             .agg(["mean", "std", "count"])
             .sort_values("mean", ascending=False))
    print("\n--- 测试集结果（每 trial 用各自 CV 选出的超参）---")
    for name, r in agg.iterrows():
        std = 0.0 if pd.isna(r["std"]) else r["std"]
        print(f"{name:<34s} {r['mean']:.4f} ± {std:.4f}  (n={int(r['count'])})")
    return agg
