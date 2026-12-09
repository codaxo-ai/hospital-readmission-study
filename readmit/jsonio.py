"""Stable JSON: sorted keys, fixed rounding, one trailing newline."""

from __future__ import annotations

import json
import math
from pathlib import Path

DIGITS = 4


def clean(value):
    """Round floats to DIGITS places and turn NaN into None, recursively."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()  # numpy scalar -> Python scalar
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return round(value, DIGITS) + 0.0  # + 0.0 turns -0.0 into 0.0
    raise TypeError(f"cannot write {type(value).__name__} to JSON")


def dumps(data) -> str:
    return json.dumps(clean(data), sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(data), encoding="utf-8")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
