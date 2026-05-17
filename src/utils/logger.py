from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from src.utils.io import write_json_file


def log_run_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    payload = dict(metadata)
    payload.setdefault("logged_at_utc", datetime.now(timezone.utc).isoformat())
    write_json_file(path, payload)
