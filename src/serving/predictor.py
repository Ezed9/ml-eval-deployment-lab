from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, DRIFT_Z_THRESHOLD
from src.data.loader import FEATURE_NAMES, TARGET_NAMES
from src.monitoring.drift import BaselineStats, detect_drift_for_record, load_baseline_stats


class ModelPredictor:
    def __init__(
        self,
        model: object,
        preprocessor: object,
        baseline_stats: BaselineStats,
        z_threshold: float = DRIFT_Z_THRESHOLD,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.baseline_stats = baseline_stats
        self.z_threshold = z_threshold

    @classmethod
    def from_artifacts(cls, artifacts_dir: Path = ARTIFACTS_DIR) -> "ModelPredictor":
        model_path = artifacts_dir / "model.joblib"
        preprocessor_path = artifacts_dir / "preprocessor.joblib"
        baseline_path = artifacts_dir / "baseline_stats.json"

        missing_files = [
            str(path.name)
            for path in [model_path, preprocessor_path, baseline_path]
            if not path.exists()
        ]
        if missing_files:
            raise FileNotFoundError(f"Missing artifacts: {', '.join(missing_files)}")

        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
        baseline_stats = load_baseline_stats(baseline_path)
        return cls(model=model, preprocessor=preprocessor, baseline_stats=baseline_stats)

    def predict_one(self, features: Mapping[str, float]) -> Dict[str, object]:
        ordered_features = {name: float(features[name]) for name in FEATURE_NAMES}
        frame = pd.DataFrame([ordered_features], columns=FEATURE_NAMES)
        transformed = self.preprocessor.transform(frame)

        predicted_class = int(self.model.predict(transformed)[0])
        probabilities = self.model.predict_proba(transformed)[0]
        probability = float(probabilities[predicted_class])

        drift_warnings = detect_drift_for_record(
            ordered_features,
            self.baseline_stats,
            z_threshold=self.z_threshold,
        )

        return {
            "predicted_class": predicted_class,
            "predicted_label": TARGET_NAMES[predicted_class],
            "probability": probability,
            "drift_warnings": drift_warnings,
        }

    def predict_dataframe(self, features_frame: pd.DataFrame) -> pd.DataFrame:
        required_columns = [feature for feature in FEATURE_NAMES if feature not in features_frame.columns]
        if required_columns:
            raise ValueError(f"Input CSV missing required columns: {required_columns}")

        rows: List[Dict[str, object]] = []
        for _, row in features_frame[FEATURE_NAMES].iterrows():
            payload = {name: float(row[name]) for name in FEATURE_NAMES}
            prediction = self.predict_one(payload)
            rows.append(
                {
                    "predicted_class": prediction["predicted_class"],
                    "predicted_label": prediction["predicted_label"],
                    "probability": prediction["probability"],
                    "drift_warning_count": len(prediction["drift_warnings"]),
                    "drift_warning_summary": "; ".join(prediction["drift_warnings"]) or "none",
                }
            )

        prediction_frame = pd.DataFrame(rows)
        return pd.concat([features_frame.reset_index(drop=True), prediction_frame], axis=1)
