from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


MetricDict = Dict[str, float | list[list[int]]]


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> MetricDict:
    matrix = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def select_best_model(model_metrics: Dict[str, MetricDict]) -> str:
    return sorted(
        model_metrics,
        key=lambda name: (
            float(model_metrics[name]["f1"]),
            float(model_metrics[name]["roc_auc"]),
        ),
        reverse=True,
    )[0]


def build_classification_report_markdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
) -> str:
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    lines = [
        "# Classification Report",
        "",
        "| Label | Precision | Recall | F1-score | Support |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, values in report.items():
        if not isinstance(values, dict):
            continue
        lines.append(
            f"| {label} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1-score']:.4f} | {values['support']:.0f} |"
        )

    return "\n".join(lines)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    axis.figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(matrix.shape[1]),
        yticks=np.arange(matrix.shape[0]),
        xticklabels=["malignant", "benign"],
        yticklabels=["malignant", "benign"],
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )

    threshold = matrix.max() / 2.0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                format(matrix[row_index, column_index], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
            )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, output_path: Path) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    axis.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    axis.set_xlim([0.0, 1.0])
    axis.set_ylim([0.0, 1.05])
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("Receiver Operating Characteristic")
    axis.legend(loc="lower right")

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
