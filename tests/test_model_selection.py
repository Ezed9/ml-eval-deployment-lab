from __future__ import annotations

from src.evaluation.metrics import select_best_model


def test_select_best_model_prioritizes_f1_then_roc_auc() -> None:
    same_f1_metrics = {
        "model_a": {"f1": 0.9, "roc_auc": 0.92},
        "model_b": {"f1": 0.9, "roc_auc": 0.95},
    }
    assert select_best_model(same_f1_metrics) == "model_b"

    higher_f1_metrics = {
        "model_a": {"f1": 0.91, "roc_auc": 0.89},
        "model_b": {"f1": 0.9, "roc_auc": 0.99},
    }
    assert select_best_model(higher_f1_metrics) == "model_a"
