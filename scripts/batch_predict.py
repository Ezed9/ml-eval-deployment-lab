from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import FEATURE_NAMES
from src.serving.predictor import ModelPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch prediction with drift warning summary.")
    parser.add_argument("--input-csv", required=True, help="Path to input CSV with model feature columns.")
    parser.add_argument("--output-csv", required=True, help="Path to output CSV with predictions.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)

    frame = pd.read_csv(input_path)
    missing_columns = [column for column in FEATURE_NAMES if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Input CSV missing required columns: {missing_columns}")

    predictor = ModelPredictor.from_artifacts()
    output_frame = predictor.predict_dataframe(frame[FEATURE_NAMES])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
