"""Standardized evaluation + plotting for the HIV_active classifier.

Usage:
    from src.evaluation import evaluate_model
    summary = evaluate_model(y_true, y_prob, threshold=0.23, out_dir="reports", model_name="champion")
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from src.config import RANDOM_STATE  # noqa: F401
except ImportError:  # pragma: no cover
    RANDOM_STATE = 42


def _prep(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape.")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true must contain both classes to compute PR/ROC metrics.")
    return y_true, y_prob


def classification_summary(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Threshold-dependent and threshold-free metrics in one dict."""
    y_true, y_prob = _prep(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def summary_table(y_true, y_prob, threshold: float = 0.5) -> pd.DataFrame:
    """Summary at 0.50 and at the tuned threshold (rows = thresholds)."""
    thresholds = [0.5] if np.isclose(threshold, 0.5) else [0.5, threshold]
    rows = []
    for t in thresholds:
        row = classification_summary(y_true, y_prob, t)
        row = {"Setting": "Default (0.50)" if np.isclose(t, 0.5) else "Tuned", **row}
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def plot_pr_curve(y_true, y_prob, threshold: Optional[float] = None, ax=None, label="Model"):
    y_true, y_prob = _prep(y_true, y_prob)
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(rec, prec, lw=2, label=f"{label} (PR-AUC = {ap:.3f})")
    ax.axhline(y_true.mean(), ls="--", c="gray", label=f"Baseline (prevalence = {y_true.mean():.3f})")
    if threshold is not None:
        y_pred = (y_prob >= threshold).astype(int)
        ax.scatter(
            [recall_score(y_true, y_pred, zero_division=0)],
            [precision_score(y_true, y_pred, zero_division=0)],
            c="red", zorder=5, label=f"Threshold = {threshold:.2f}",
        )
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    return ax


def plot_roc_curve(y_true, y_prob, threshold: Optional[float] = None, ax=None, label="Model"):
    y_true, y_prob = _prep(y_true, y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"{label} (ROC-AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", c="gray", label="Chance")
    if threshold is not None:
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        ax.scatter([fp / max(fp + tn, 1)], [tp / max(tp + fn, 1)], c="red", zorder=5,
                   label=f"Threshold = {threshold:.2f}")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    return ax


def plot_confusion_matrices(y_true, y_prob, threshold: float, axes=None):
    """Side-by-side confusion matrices at 0.50 and the tuned threshold."""
    y_true, y_prob = _prep(y_true, y_prob)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, t, name in zip(axes, [0.5, threshold], ["Default", "Tuned"]):
        cm = confusion_matrix(y_true, (y_prob >= t).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Inactive", "Active"],
               yticklabels=["Inactive", "Active"], xlabel="Predicted", ylabel="Actual",
               title=f"{name} threshold = {t:.2f}")
    return axes


def evaluate_model(y_true, y_prob, threshold: float = 0.5, out_dir: str = "reports",
                   model_name: str = "model", show: bool = False) -> pd.DataFrame:
    """Compute metrics, save PR / ROC / confusion-matrix PNGs and a summary CSV.

    Returns the summary table (0.50 vs tuned threshold).
    """
    y_true, y_prob = _prep(y_true, y_prob)
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    plot_pr_curve(y_true, y_prob, threshold, ax, label=model_name)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{model_name}_pr_curve.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    plot_roc_curve(y_true, y_prob, threshold, ax, label=model_name)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{model_name}_roc_curve.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    plot_confusion_matrices(y_true, y_prob, threshold, axes)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{model_name}_confusion_matrices.png"), dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    table = summary_table(y_true, y_prob, threshold)
    table.to_csv(os.path.join(out_dir, f"{model_name}_metrics.csv"), index=False)
    return table


def tune_threshold(y_true, y_prob) -> float:
    """Pick the threshold that maximizes F1 on the PR curve (use validation data, not test)."""
    y_true, y_prob = _prep(y_true, y_prob)
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Evaluate predictions from a CSV with y_true,y_prob columns.")
    p.add_argument("csv"); p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default="reports"); p.add_argument("--name", default="model")
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    print(evaluate_model(df["y_true"], df["y_prob"], a.threshold, a.out, a.name).to_string(index=False))
