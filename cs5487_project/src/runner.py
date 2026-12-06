"""Step 2: 交叉验证与最终评估的统一编排。"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from .data import N_CLASSES, PROJECT_ROOT, build_preprocessor

RESULTS_DIR = PROJECT_ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
CSV_PATH = RESULTS_DIR / "results.csv"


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


def evaluate(y_true, y_pred):
    """总体 acc、macro F1、混淆矩阵与每类 P/R/F1。"""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))),
        "report": report,
    }


def predictor_tag(method, pre_cfg):
    """结果表与文件名共用的标识，例如 lda__std__pca100。"""
    parts = [method, pre_cfg.get("kind", "raw")]
    if pre_cfg.get("pca_dim"):
        parts.append(f"pca{pre_cfg['pca_dim']}")
    return "__".join(parts)


def run_final(make_model, pre_cfg, X, y, trial, method, params=None, save=True):
    """在 trial 的全量训练集上 fit，测试集只 transform 并评估一次。

    返回 (结果表行, 指标字典)；save=True 时同时落盘预测 npz 并追加 csv。
    """
    pre = build_preprocessor(**pre_cfg)
    X_tr = pre.fit_transform(X[trial.train_idx])
    X_te = pre.transform(X[trial.test_idx])
    model = make_model().fit(X_tr, y[trial.train_idx])

    y_true = y[trial.test_idx]
    y_pred = model.predict(X_te)
    metrics = evaluate(y_true, y_pred)
    tag = predictor_tag(method, pre_cfg)

    row = {
        "method": tag,
        "trial": trial.tag,
        "acc": round(metrics["acc"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        **(params or {}),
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
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not path.exists(),
                              float_format="%.4f")


def reset_results():
    """清空 results.csv，避免重跑时同一方法出现两行。"""
    if CSV_PATH.exists():
        CSV_PATH.unlink()
        print(f"已清空 {CSV_PATH.name}")


def summarize(rows):
    """把多个 trial 的结果按方法聚合为 mean±std，便于直接进报告。"""
    df = pd.DataFrame(rows)
    agg = df.groupby("method")["acc"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    print("\n--- 测试集结果 ---")
    for method, r in agg.iterrows():
        std = 0.0 if pd.isna(r["std"]) else r["std"]
        print(f"{method:<32s} {r['mean']:.4f} ± {std:.4f}")
    return agg
