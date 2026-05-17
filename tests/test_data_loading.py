from __future__ import annotations

from src.data.loader import FEATURE_NAMES, load_breast_cancer_data, validate_dataset


def test_data_loading_works() -> None:
    bundle = load_breast_cancer_data()
    validate_dataset(bundle.features, bundle.target)

    assert bundle.features.shape[0] > 0
    assert bundle.features.shape[1] == len(FEATURE_NAMES)
    assert set(bundle.target.unique().tolist()) == {0, 1}
