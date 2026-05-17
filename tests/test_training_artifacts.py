from __future__ import annotations

import shutil
from pathlib import Path

from src.training.train import train_and_evaluate


def test_model_training_saves_artifacts() -> None:
    output_root = Path("tests/test_outputs")
    artifacts_dir = output_root / "artifacts"
    reports_dir = output_root / "reports"

    if output_root.exists():
        shutil.rmtree(output_root)

    summary = train_and_evaluate(seed=123, artifacts_dir=artifacts_dir, reports_dir=reports_dir)

    assert summary["selected_model"] in {"logistic_regression", "random_forest"}

    assert (artifacts_dir / "model.joblib").exists()
    assert (artifacts_dir / "preprocessor.joblib").exists()
    assert (artifacts_dir / "baseline_stats.json").exists()

    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "classification_report.md").exists()
    assert (reports_dir / "confusion_matrix.png").exists()
    assert (reports_dir / "roc_curve.png").exists()
