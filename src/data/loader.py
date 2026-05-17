from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import DATASET_SOURCE


def sanitize_feature_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


_DATASET_METADATA = load_breast_cancer()
FEATURE_NAMES = [sanitize_feature_name(name) for name in _DATASET_METADATA.feature_names]
TARGET_NAMES = [str(name) for name in _DATASET_METADATA.target_names]


@dataclass(frozen=True)
class DatasetBundle:
    features: pd.DataFrame
    target: pd.Series
    feature_names: List[str]
    target_names: List[str]
    source: str


def load_breast_cancer_data() -> DatasetBundle:
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data.copy()
    rename_map = {column: sanitize_feature_name(column) for column in features.columns}
    features = features.rename(columns=rename_map)
    target = dataset.target.astype(int).rename("target")

    return DatasetBundle(
        features=features,
        target=target,
        feature_names=list(features.columns),
        target_names=[str(name) for name in dataset.target_names],
        source=DATASET_SOURCE,
    )


def validate_dataset(features: pd.DataFrame, target: pd.Series) -> None:
    if features.empty:
        raise ValueError("Features dataframe is empty.")
    if target.empty:
        raise ValueError("Target series is empty.")
    if features.isnull().any().any():
        raise ValueError("Features contain null values.")
    if target.isnull().any():
        raise ValueError("Target contains null values.")

    non_numeric_columns = features.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric_columns:
        raise ValueError(f"Features contain non-numeric columns: {non_numeric_columns}")

    unique_targets = set(target.unique().tolist())
    if unique_targets - {0, 1}:
        raise ValueError("Target contains unexpected class values.")


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
    seed: int,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=seed,
        stratify=target,
    )
