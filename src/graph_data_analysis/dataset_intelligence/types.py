"""Internal types for the Dataset Intelligence Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from graph_data_analysis.schemas.dataset import IngestionReport, SourceInfo


@dataclass(slots=True)
class LoadedDataset:
    """A loaded tabular dataset plus ingestion metadata."""

    dataframe: pd.DataFrame
    source_info: SourceInfo
    ingestion_report: IngestionReport
    original_to_normalized: dict[str, str]


@dataclass(slots=True)
class DatasetIntelligenceConfig:
    """Runtime knobs for profiling and context compression."""

    sample_row_limit: int = 5
    sample_value_limit: int = 5
    top_value_limit: int = 5
    max_context_columns: int = 14
    high_missing_threshold: float = 0.30
    medium_missing_threshold: float = 0.10
    unique_id_threshold: float = 0.95
    low_cardinality_threshold: float = 0.30
    datetime_parse_threshold: float = 0.80
    numeric_parse_threshold: float = 0.90
    outlier_rate_threshold: float = 0.05
    severe_outlier_rate_threshold: float = 0.20
    max_rows_for_exact_profile: int = 200_000
    enable_llm_role_hints: bool = False
    llm_hint_confidence_threshold: float = 0.55
    llm_hint_weight: float = 0.25
    max_llm_hint_columns: int = 12


JsonDict = dict[str, Any]
