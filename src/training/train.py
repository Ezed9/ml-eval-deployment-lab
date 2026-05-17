from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ARTIFACTS_DIR, DEFAULT_SEED, DRIFT_Z_THRESHOLD, REPORTS_DIR
from src.data.loader import load_breast_cancer_data, split_dataset, validate_dataset
from src.evaluation.metrics import (
    build_classification_report_markdown,
    calculate_classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    select_best_model,
)
from src.features.preprocessing import build_preprocessor, fit_transform_preprocessor, transform_with_preprocessor
from src.monitoring.drift import compute_baseline_stats, save_baseline_stats
from src.utils.io import write_json_file
from src.utils.logger import log_run_metadata


RunSummary = Dict[str, Any]


def train_and_evaluate(
    seed: int = DEFAULT_SEED,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> RunSummary:
    dataset = load_breast_cancer_data()
    validate_dataset(dataset.features, dataset.target)

    x_train, x_val, y_train, y_val = split_dataset(dataset.features, dataset.target, seed=seed)

    preprocessor = build_preprocessor(dataset.feature_names)
    x_train_processed = fit_transform_preprocessor(preprocessor, x_train)
    x_val_processed = transform_with_preprocessor(preprocessor, x_val)

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    }

    model_metrics: Dict[str, Dict[str, Any]] = {}
    predictions: Dict[str, Dict[str, Any]] = {}

    for model_name, model in models.items():
        model.fit(x_train_processed, y_train)
        y_pred = model.predict(x_val_processed)
        y_proba = model.predict_proba(x_val_processed)[:, 1]

        model_metrics[model_name] = {
            "metrics": calculate_classification_metrics(y_val.to_numpy(), y_pred, y_proba),
            "params": model.get_params(),
        }
        predictions[model_name] = {"y_pred": y_pred, "y_proba": y_proba}

    best_model_name = select_best_model({name: value["metrics"] for name, value in model_metrics.items()})
    best_model = models[best_model_name]

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, artifacts_dir / "model.joblib")
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")

    baseline_stats = compute_baseline_stats(x_train)
    save_baseline_stats(baseline_stats, artifacts_dir / "baseline_stats.json")

    best_predictions = predictions[best_model_name]
    classification_markdown = build_classification_report_markdown(
        y_val.to_numpy(),
        best_predictions["y_pred"],
        dataset.target_names,
    )
    (reports_dir / "classification_report.md").write_text(classification_markdown, encoding="utf-8")

    plot_confusion_matrix(y_val.to_numpy(), best_predictions["y_pred"], reports_dir / "confusion_matrix.png")
    plot_roc_curve(y_val.to_numpy(), best_predictions["y_proba"], reports_dir / "roc_curve.png")

    timestamp = datetime.now(timezone.utc).isoformat()
    metrics_payload: RunSummary = {
        "timestamp_utc": timestamp,
        "dataset_source": dataset.source,
        "seed": seed,
        "selection_rule": "highest F1, tie-breaker ROC-AUC",
        "selected_model": best_model_name,
        "drift_z_threshold": DRIFT_Z_THRESHOLD,
        "models": model_metrics,
    }
    write_json_file(reports_dir / "metrics.json", metrics_payload)

    run_metadata = {
        "timestamp_utc": timestamp,
        "dataset_source": dataset.source,
        "seed": seed,
        "model_params": {name: details["params"] for name, details in model_metrics.items()},
        "selected_model": best_model_name,
        "selected_metrics": model_metrics[best_model_name]["metrics"],
        "selection_rule": "highest F1, tie-breaker ROC-AUC",
    }
    log_run_metadata(reports_dir / "run_metadata.json", run_metadata)

    return metrics_payload
