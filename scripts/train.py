from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import train_and_evaluate


if __name__ == "__main__":
    metrics = train_and_evaluate()
    print(json.dumps({"selected_model": metrics["selected_model"]}, indent=2))
