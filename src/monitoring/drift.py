from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping

import pandas as pd


BaselineStats = Dict[str, Dict[str, float]]


def compute_baseline_stats(features: pd.DataFrame) -> BaselineStats:
    baseline: BaselineStats = {}
    for column in features.columns:
        series = features[column].astype(float)
        baseline[column] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return baseline


def save_baseline_stats(baseline: BaselineStats, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")


def load_baseline_stats(path: Path) -> BaselineStats:
    return json.loads(path.read_text(encoding="utf-8"))


def detect_drift_for_record(
    record: Mapping[str, float],
    baseline: BaselineStats,
    z_threshold: float,
) -> List[str]:
    warnings: List[str] = []
    for feature, stats in baseline.items():
        if feature not in record:
            continue

        value = float(record[feature])
        lower_bound = float(stats["min"])
        upper_bound = float(stats["max"])
        if value < lower_bound or value > upper_bound:
            warnings.append(f"{feature}: outside training min/max range")
            continue

        std_value = float(stats["std"])
        if std_value > 0:
            z_score = abs((value - float(stats["mean"])) / std_value)
            if z_score > z_threshold:
                warnings.append(f"{feature}: z-score {z_score:.2f} > {z_threshold:.2f}")

    return warnings
