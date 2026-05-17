from __future__ import annotations

import pytest

from src.config import ARTIFACTS_DIR, REPORTS_DIR
from src.data.loader import FEATURE_NAMES, load_breast_cancer_data
from src.serving.predictor import ModelPredictor
from src.training.train import train_and_evaluate


@pytest.fixture(scope="module", autouse=True)
def ensure_artifacts() -> None:
    required_files = [
        ARTIFACTS_DIR / "model.joblib",
        ARTIFACTS_DIR / "preprocessor.joblib",
        ARTIFACTS_DIR / "baseline_stats.json",
        REPORTS_DIR / "metrics.json",
    ]
    if not all(path.exists() for path in required_files):
        train_and_evaluate()


def test_batch_prediction_includes_drift_warning_columns() -> None:
    dataset = load_breast_cancer_data()
    features = dataset.features[FEATURE_NAMES].head(3)
    predictor = ModelPredictor.from_artifacts()

    predictions = predictor.predict_dataframe(features)

    expected_columns = {
        *FEATURE_NAMES,
        "predicted_class",
        "predicted_label",
        "probability",
        "drift_warning_count",
        "drift_warning_summary",
    }
    assert expected_columns.issubset(predictions.columns)
