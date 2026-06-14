"""Small utility functions shared by Dataset Intelligence modules."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def make_dataset_id(path: str | Path) -> str:
    """Create a stable, readable dataset id from a file path."""

    file_path = Path(path)
    digest = hashlib.sha1(str(file_path.resolve()).encode("utf-8")).hexdigest()[:8]
    slug = normalize_column_name(file_path.stem) or "dataset"
    return f"ds_{slug}_{digest}"


def file_sha1(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str | None:
    """Hash a local file for stable dataset references."""

    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return None
    digest = hashlib.sha1()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_column_name(name: str) -> str:
    """Normalize a column name while preserving readable words."""

    normalized = str(name).strip().lower()
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = re.sub(r"[^\w]+", "_", normalized, flags=re.UNICODE)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unnamed"


def deduplicate_names(names: Iterable[str]) -> list[str]:
    """Make a list of names unique by appending numeric suffixes."""

    seen: dict[str, int] = {}
    result: list[str] = []
    for name in names:
        base = normalize_column_name(name)
        count = seen.get(base, 0)
        if count == 0:
            result.append(base)
        else:
            result.append(f"{base}_{count + 1}")
        seen[base] = count + 1
    return result


def to_jsonable(value: Any) -> Any:
    """Convert common pandas/numpy scalar values into JSON-friendly values."""

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def clean_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a list of DataFrame records into JSON-friendly dictionaries."""

    return [{key: to_jsonable(value) for key, value in row.items()} for row in records]


def safe_ratio(numerator: int | float, denominator: int | float) -> float:
    """Return a rounded ratio while handling zero denominators."""

    if not denominator:
        return 0.0
    return round(float(numerator) / float(denominator), 6)


def rounded(value: float | int | None, digits: int = 6) -> float | None:
    """Round numeric values while preserving None."""

    if value is None:
        return None
    try:
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
    except (TypeError, ValueError):
        return None
    return round(float(value), digits)
