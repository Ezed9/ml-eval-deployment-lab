from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.config import ARTIFACTS_DIR
from src.data.loader import FEATURE_NAMES
from src.serving.predictor import ModelPredictor
from src.serving.schemas import HealthResponse, PredictionRequest, PredictionResponse

app = FastAPI(title="ML Evaluation and Deployment Lab", version="1.0.0")

_predictor: ModelPredictor | None = None


def _artifact_paths() -> list[Path]:
    return [
        ARTIFACTS_DIR / "model.joblib",
        ARTIFACTS_DIR / "preprocessor.joblib",
        ARTIFACTS_DIR / "baseline_stats.json",
    ]


def _artifacts_available() -> bool:
    return all(path.exists() for path in _artifact_paths())


def get_predictor() -> ModelPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ModelPredictor.from_artifacts()
    return _predictor


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=_artifacts_available())


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    try:
        predictor = get_predictor()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    feature_payload = {feature: float(getattr(payload, feature)) for feature in FEATURE_NAMES}
    result = predictor.predict_one(feature_payload)
    return PredictionResponse(class_=result["predicted_class"], **result)
