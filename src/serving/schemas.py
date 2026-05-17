from __future__ import annotations

from typing import List

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, create_model

from src.data.loader import FEATURE_NAMES

PredictionRequest = create_model(
    "PredictionRequest",
    __config__=ConfigDict(extra="forbid"),
    **{feature: (StrictFloat, Field(..., description=f"{feature} input feature")) for feature in FEATURE_NAMES},
)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_: int = Field(alias="class")
    predicted_class: int
    predicted_label: str
    probability: float
    drift_warnings: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
