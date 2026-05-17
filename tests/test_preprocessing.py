from __future__ import annotations

from src.data.loader import load_breast_cancer_data, split_dataset
from src.features.preprocessing import build_preprocessor, fit_transform_preprocessor


def test_preprocessing_returns_expected_shape() -> None:
    bundle = load_breast_cancer_data()
    x_train, _, _, _ = split_dataset(bundle.features, bundle.target, seed=42)

    preprocessor = build_preprocessor(bundle.feature_names)
    transformed = fit_transform_preprocessor(preprocessor, x_train)

    assert transformed.shape[0] == x_train.shape[0]
    assert transformed.shape[1] == len(bundle.feature_names)
