"""Step 6: 结果汇总表与报告图表。只读 results/ 与数据缓存，不重训任何模型。"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from . import data
from .runner import CSV_PATH, PRED_DIR, RESULTS_DIR, load_sweep

FIG_DIR = data.PROJECT_ROOT / "figures"
SUMMARY_PATH = RESULTS_DIR / "summary.md"
BASELINE = "1nn__raw (default)"


def base_group(tag):
    """剥掉超参数段，得到方法族名：nb__raw__var_smoothing=0.1 -> nb__raw。"""
    return "__".join(part for part in str(tag).split("__") if "=" not in part)


def variant_group(row):
    """方法族 + 是否调过参。NB 跑过默认和调参两轮，不区分会把它们平均成一行。"""
    base = base_group(row["method"])
    tuned = any(pd.notna(row.get(col)) for col in ("var_smoothing", "shrinkage"))
    return base if tuned else f"{base} (default)"


def load_results(path=CSV_PATH):
    """读结果表，并按 method 重新推导方法族标签（旧行没有 group 列也能兼容）。"""
    df = pd.read_csv(path)
    df["group"] = df.apply(variant_group, axis=1)
    return df


def summary_table(df):
    """按方法族聚合：不同 trial 各自选出的超参数合并成一行。"""
    return (df.groupby("group")
              .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                   f1_mean=("macro_f1", "mean"), n=("acc", "count"))
              .reset_index()
              .sort_values("acc_mean", ascending=False))


def markdown_table(summary, baseline=BASELINE):
    """生成可直接贴进报告的 markdown 表。"""
    hit = summary.loc[summary["group"] == baseline, "acc_mean"]
    base = float(hit.iloc[0]) if len(hit) else float("nan")

    lines = ["| 方法族 | 测试准确率 (mean ± std) | macro F1 | n | 相对基线 |",
             "| :--- | :--- | :--- | :--- | :--- |"]
    for _, row in summary.iterrows():
        std = 0.0 if pd.isna(row["acc_std"]) else row["acc_std"]
        if row["group"] == baseline:
            delta = "— (baseline)"
        elif np.isnan(base):
            delta = "n/a"
        else:
            delta = f"{(row['acc_mean'] - base) * 100:+.2f} pt"
        lines.append(f"| {row['group']} | {row['acc_mean']:.4f} ± {std:.4f} | "
                     f"{row['f1_mean']:.4f} | {int(row['n'])} | {delta} |")
    return "\n".join(lines)


def prediction_path(df, group, trial):
    """定位某个方法族在某个 trial 上实际采用的那次预测（含选中的超参）。"""
    sub = df[(df["group"] == group) & (df["trial"] == trial)]
    if sub.empty:
        return None
    tag = sub.sort_values("acc").iloc[-1]["method"]
    path = PRED_DIR / f"{trial}__{tag}.npz"
    return path if path.exists() else None


def load_prediction(path):
    with np.load(path) as npz:
        return {key: npz[key] for key in ("y_true", "y_pred", "test_idx")}


def plot_confusions(df, groups, trial, path):
    """同一 trial 上并排比较多个方法的混淆矩阵。"""
    found = [(g, prediction_path(df, g, trial)) for g in groups]
    found = [(g, p) for g, p in found if p is not None]
    if not found:
        return None

    fig, axes = plt.subplots(1, len(found), figsize=(5.4 * len(found), 4.8))
    for ax, (group, file) in zip(np.atleast_1d(axes), found):
        pred = load_prediction(file)
        cm = confusion_matrix(pred["y_true"], pred["y_pred"], labels=list(range(10)))
        acc = float(np.mean(pred["y_true"] == pred["y_pred"]))

        ax.imshow(cm, cmap="Blues")
        threshold = cm.max() / 2.0
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=7, color="white" if cm[i, j] > threshold else "black")
        ax.set_title(f"{group}  (acc={acc:.4f})", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))

    fig.suptitle(f"Confusion matrices on {trial}", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_errors(X, df, group, trial, path, n=10):
    """错分样本拼图：看清模型到底把哪些笔画看错了。"""
    file = prediction_path(df, group, trial)
    if file is None:
        return None

    pred = load_prediction(file)
    X_te = X[pred["test_idx"]]
    wrong = np.flatnonzero(pred["y_true"] != pred["y_pred"])
    if wrong.size == 0:
        return None

    rng = np.random.default_rng(0)
    picked = rng.choice(wrong, size=min(n, wrong.size), replace=False)

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for ax, idx in zip(axes.ravel(), picked):
        ax.imshow(X_te[idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {pred['y_true'][idx]} → pred {pred['y_pred'][idx]}",
                     fontsize=10, color="crimson")
        ax.axis("off")
    for ax in axes.ravel()[picked.size:]:
        ax.axis("off")

    fig.suptitle(f"{group}: {wrong.size} errors out of {len(pred['y_true'])} "
                 f"({1 - wrong.size / len(pred['y_true']):.2%} correct)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pca_variance(X_train, path, max_dim=200, marks=(50, 100)):
    """累计解释方差曲线：说明降维到 50/100 保留了多少信息。"""
    pca = PCA(n_components=max_dim, random_state=0).fit(X_train)
    cum = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(np.arange(1, max_dim + 1), cum * 100, color="C0")
    for dim in marks:
        if dim <= max_dim:
            ax.axvline(dim, ls="--", lw=0.8, color="gray")
            ax.annotate(f"{dim}: {cum[dim - 1] * 100:.2f}%",
                        xy=(dim, cum[dim - 1] * 100), xytext=(dim + 6, cum[dim - 1] * 100 - 7),
                        fontsize=9, arrowprops={"arrowstyle": "-", "lw": 0.7})
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("PCA on raw pixels (trial0 training set)", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_acc_bars(summary, path, baseline=BASELINE):
    """各方法族测试准确率对比，附 1-NN 基线参考线。"""
    ordered = summary.sort_values("acc_mean")
    std = ordered["acc_std"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(8.4, 0.5 * len(ordered) + 1.6))
    ax.barh(ordered["group"], ordered["acc_mean"], xerr=std, capsize=3, color="C0")
    hit = summary.loc[summary["group"] == baseline, "acc_mean"]
    if len(hit):
        ax.axvline(float(hit.iloc[0]), ls="--", lw=1.0, color="crimson")
        ax.annotate("1-NN baseline", xy=(float(hit.iloc[0]), 0),
                    xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="bottom", color="crimson", fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Test accuracy")
    ax.set_title("Method comparison (mean ± std over 2 official trials)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_param_curves(sweep, path):
    """参数敏感性：NB 的 smoothing、BDR 的收缩系数、BDR 的降维维度。"""
    if sweep is None or len(sweep) == 0:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))

    nb = sweep[sweep["model"] == "nb"]
    for dim, group in nb.groupby("pca_dim"):
        stats = group.groupby("value")["cv_mean"].agg(["mean", "std"]).reset_index()
        axes[0].errorbar(stats["value"], stats["mean"], yerr=stats["std"].fillna(0.0),
                         marker="o", ms=4, capsize=3,
                         label="raw pixels" if dim == 0 else f"PCA {dim}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("var_smoothing")
    axes[0].set_title("NB BDR: variance smoothing", fontsize=10)
    axes[0].legend(fontsize=8)

    gb = sweep[sweep["model"] == "gbdr"]
    for dim in (50, 75, 100):
        group = gb[gb["pca_dim"] == dim]
        if group.empty:
            continue
        stats = group.groupby("value")["cv_mean"].agg(["mean", "std"]).reset_index()
        axes[1].errorbar(stats["value"], stats["mean"], yerr=stats["std"].fillna(0.0),
                         marker="o", ms=4, capsize=3, label=f"PCA {dim}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"relative shrinkage $\alpha$")
    axes[1].set_title("Full-covariance BDR: shrinkage", fontsize=10)
    axes[1].legend(fontsize=8)

    stats = (gb.groupby(["pca_dim", "trial"])["cv_mean"].max()
               .groupby("pca_dim").agg(["mean", "std"]).reset_index())
    axes[2].errorbar(stats["pca_dim"], stats["mean"], yerr=stats["std"].fillna(0.0),
                     marker="s", ms=4, capsize=3, color="C2")
    axes[2].set_xlabel("PCA dimension")
    axes[2].set_title("Full-covariance BDR: dimension (best $\\alpha$)", fontsize=10)

    for ax in axes:
        ax.set_ylabel("5-fold CV accuracy")
        ax.set_ylim(0.60, 0.98)
        ax.grid(alpha=0.3)
    fig.suptitle("Parameter sensitivity (cross-validation on the training half only)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_figures(X, y, df, summary, trial=None):
    """生成报告用的全部图表，返回保存路径列表。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trial = trial or data.load_splits()[0]
    best_group = summary.iloc[0]["group"]
    compare = list(dict.fromkeys([BASELINE, "nb__raw", best_group]))

    paths = [
        plot_confusions(df, compare, trial.tag, FIG_DIR / "confusion_compare.png"),
        plot_confusions(df, [best_group], trial.tag, FIG_DIR / "confusion_best.png"),
        plot_errors(X, df, best_group, trial.tag, FIG_DIR / "error_samples.png"),
        plot_pca_variance(X[trial.train_idx], FIG_DIR / "pca_variance.png"),
        plot_param_curves(load_sweep(), FIG_DIR / "param_curves.png"),
        plot_acc_bars(summary, FIG_DIR / "acc_by_group.png"),
    ]
    return [p for p in paths if p is not None]
