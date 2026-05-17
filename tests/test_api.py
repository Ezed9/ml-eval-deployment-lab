from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from src.config import ARTIFACTS_DIR, REPORTS_DIR
from src.data.loader import FEATURE_NAMES, load_breast_cancer_data
from src.serving.app import app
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


def _valid_payload() -> dict[str, float]:
    dataset = load_breast_cancer_data()
    first_row = dataset.features.iloc[0]
    return {feature: float(first_row[feature]) for feature in FEATURE_NAMES}


def test_predict_endpoint_returns_class_probability_and_drift_warnings() -> None:
    client = TestClient(app)
    response = client.post("/predict", json=_valid_payload())

    assert response.status_code == 200
    data = response.json()
    assert "class" in data
    assert "predicted_class" in data
    assert "probability" in data
    assert "drift_warnings" in data
    assert data["class"] == data["predicted_class"]
    assert isinstance(data["drift_warnings"], list)
    assert 0.0 <= data["probability"] <= 1.0


def test_predict_endpoint_invalid_input_returns_422() -> None:
    client = TestClient(app)
    payload = _valid_payload()
    payload["mean_radius"] = "bad-value"

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_health_endpoint_returns_status_and_model_loaded() -> None:
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
