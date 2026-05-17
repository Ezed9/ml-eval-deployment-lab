from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor(feature_names: Sequence[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("scaler", StandardScaler())]),
                list(feature_names),
            )
        ],
        remainder="drop",
    )


def fit_transform_preprocessor(preprocessor: ColumnTransformer, features: pd.DataFrame) -> np.ndarray:
    return preprocessor.fit_transform(features)


def transform_with_preprocessor(preprocessor: ColumnTransformer, features: pd.DataFrame) -> np.ndarray:
    return preprocessor.transform(features)
