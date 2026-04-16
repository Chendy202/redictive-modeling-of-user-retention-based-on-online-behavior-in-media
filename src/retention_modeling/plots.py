from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .modeling import FitArtifacts
from .utils import ensure_dir


plt.rcParams.update({"figure.dpi": 200})


def save_class_histogram(user_df: pd.DataFrame, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    counts = user_df["label"].value_counts().sort_index()
    labels = ["Churned (0)", "Retained (1)"]
    values = [counts.get(0, 0), counts.get(1, 0)]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(labels, values)
    ax.set_title("User Retention Class Histogram")
    ax.set_ylabel("Number of Users")
    for i, value in enumerate(values):
        ax.text(i, value, str(value), ha="center", va="bottom")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_feature_boxplots(user_df: pd.DataFrame, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    features = [
        ("rating_frequency_per_day", "Rating Frequency"),
        ("avg_inter_rating_time_days", "Inter-Rating Time"),
        ("genre_diversity_entropy", "Genre Diversity"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    label_names = {0: "Churned", 1: "Retained"}

    for ax, (column, title) in zip(axes, features):
        grouped = [
            user_df.loc[user_df["label"] == 0, column].dropna().to_numpy(),
            user_df.loc[user_df["label"] == 1, column].dropna().to_numpy(),
        ]
        ax.boxplot(grouped, labels=[label_names[0], label_names[1]])
        ax.set_title(title)
        ax.set_ylabel(column)

    fig.suptitle("Feature Distribution by Class")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_roc_curves(fits: list[FitArtifacts], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(7, 5))
    for fit in fits:
        fpr, tpr, _ = fit.metrics["roc_curve"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{fit.model_name} (AUC={fit.metrics['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_title("ROC Curves for All Models")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_precision_recall_curves(fits: list[FitArtifacts], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig, ax = plt.subplots(figsize=(7, 5))
    for fit in fits:
        recall, precision = fit.metrics["precision_recall_curve"]
        ax.plot(recall, precision, linewidth=2, label=f"{fit.model_name}")
    ax.set_title("Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(fits: list[FitArtifacts], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig, axes = plt.subplots(1, len(fits), figsize=(4 * len(fits), 4), constrained_layout=True)
    if len(fits) == 1:
        axes = [axes]

    for ax, fit in zip(axes, fits):
        cm = fit.metrics["confusion_matrix"].astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm, row_sums, where=row_sums != 0)
        im = ax.imshow(norm_cm, vmin=0.0, vmax=1.0)
        ax.set_title(fit.model_name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Churned", "Retained"], rotation=45, ha="right")
        ax.set_yticklabels(["Churned", "Retained"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{norm_cm[i, j]:.2f}", ha="center", va="center")
    fig.suptitle("Confusion Matrix Heatmaps (Normalized)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_metric_comparison(performance_df: pd.DataFrame, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
    x = np.arange(len(performance_df))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, metric in enumerate(metrics):
        ax.bar(x + idx * width, performance_df[metric].to_numpy(), width, label=metric)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(performance_df["Model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Performance Comparison Chart")
    ax.set_ylabel("Score")
    ax.legend(frameon=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(importance_df: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    ensure_dir(output_path.parent)
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Feature Importance Plot")
    ax.set_xlabel("Importance")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
