"""Deterministic structural profiling for tabular datasets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import warnings

import pandas as pd
from pandas.api import types as pdt

from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.dataset_intelligence.utils import rounded, safe_ratio, to_jsonable
from graph_data_analysis.schemas.common import PhysicalType
from graph_data_analysis.schemas.dataset import (
    ColumnProfile,
    DatasetProfile,
    DatetimeStats,
    NumericStats,
    TextStats,
    ValueCount,
)


class StructuralProfiler:
    """Build table-level and column-level profiles using pandas."""

    def __init__(self, config: DatasetIntelligenceConfig | None = None) -> None:
        self.config = config or DatasetIntelligenceConfig()

    def profile(
        self,
        dataframe: pd.DataFrame,
        *,
        original_to_normalized: Mapping[str, str] | None = None,
    ) -> DatasetProfile:
        normalized_to_original = {
            normalized: original
            for original, normalized in (original_to_normalized or {}).items()
        }
        row_count = int(dataframe.shape[0])
        duplicate_row_count = int(dataframe.duplicated().sum()) if row_count else 0
        column_profiles = [
            self._profile_column(
                name=column,
                original_name=normalized_to_original.get(column, column),
                series=dataframe[column],
                row_count=row_count,
            )
            for column in dataframe.columns
        ]
        return DatasetProfile(
            row_count=row_count,
            column_count=int(dataframe.shape[1]),
            columns=[str(column) for column in dataframe.columns],
            duplicate_row_count=duplicate_row_count,
            duplicate_rate=safe_ratio(duplicate_row_count, row_count),
            memory_size_bytes=int(dataframe.memory_usage(deep=True).sum()),
            column_profiles=column_profiles,
        )

    def _profile_column(
        self,
        *,
        name: str,
        original_name: str,
        series: pd.Series,
        row_count: int,
    ) -> ColumnProfile:
        missing_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        sample_values = [
            to_jsonable(value)
            for value in series.dropna().head(self.config.sample_value_limit).tolist()
        ]
        top_values = self._top_values(series, row_count)
        numeric_series, numeric_parse_rate = self._to_numeric(series)
        datetime_series, datetime_parse_rate = self._to_datetime(series)
        physical_type = self._infer_physical_type(
            series=series,
            numeric_parse_rate=numeric_parse_rate,
            datetime_parse_rate=datetime_parse_rate,
        )

        numeric_stats = None
        if physical_type in {PhysicalType.INTEGER, PhysicalType.FLOAT}:
            numeric_stats = self._numeric_stats(numeric_series)

        datetime_stats = None
        if datetime_parse_rate > 0:
            datetime_stats = self._datetime_stats(datetime_series, datetime_parse_rate)

        text_stats = None
        if physical_type in {PhysicalType.STRING, PhysicalType.CATEGORY, PhysicalType.MIXED}:
            text_stats = self._text_stats(series)

        return ColumnProfile(
            name=name,
            original_name=original_name,
            physical_type=physical_type,
            pandas_dtype=str(series.dtype),
            missing_count=missing_count,
            missing_rate=safe_ratio(missing_count, row_count),
            unique_count=unique_count,
            unique_ratio=safe_ratio(unique_count, max(row_count - missing_count, 0)),
            sample_values=sample_values,
            top_values=top_values,
            numeric_stats=numeric_stats,
            datetime_stats=datetime_stats,
            text_stats=text_stats,
            parse_hints={
                "numeric_parse_success_rate": rounded(numeric_parse_rate),
                "datetime_parse_success_rate": rounded(datetime_parse_rate),
            },
        )

    def _top_values(self, series: pd.Series, row_count: int) -> list[ValueCount]:
        counts = series.dropna().value_counts().head(self.config.top_value_limit)
        return [
            ValueCount(value=to_jsonable(value), count=int(count), ratio=safe_ratio(int(count), row_count))
            for value, count in counts.items()
        ]

    def _to_numeric(self, series: pd.Series) -> tuple[pd.Series, float]:
        non_missing = series.dropna()
        if non_missing.empty:
            return pd.Series(dtype="float64"), 0.0
        numeric = pd.to_numeric(non_missing, errors="coerce")
        return numeric, safe_ratio(int(numeric.notna().sum()), len(non_missing))

    def _to_datetime(self, series: pd.Series) -> tuple[pd.Series, float]:
        non_missing = series.dropna()
        if non_missing.empty:
            return pd.Series(dtype="datetime64[ns]"), 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(non_missing, errors="coerce")
        return parsed, safe_ratio(int(parsed.notna().sum()), len(non_missing))

    def _infer_physical_type(
        self,
        *,
        series: pd.Series,
        numeric_parse_rate: float,
        datetime_parse_rate: float,
    ) -> PhysicalType:
        if pdt.is_bool_dtype(series):
            return PhysicalType.BOOLEAN
        if pdt.is_datetime64_any_dtype(series):
            return PhysicalType.DATETIME
        if pdt.is_integer_dtype(series):
            return PhysicalType.INTEGER
        if pdt.is_float_dtype(series):
            return PhysicalType.FLOAT
        if datetime_parse_rate >= self.config.datetime_parse_threshold:
            return PhysicalType.DATETIME
        if numeric_parse_rate >= self.config.numeric_parse_threshold:
            return PhysicalType.FLOAT
        non_missing = series.dropna()
        if non_missing.empty:
            return PhysicalType.UNKNOWN
        unique_ratio = safe_ratio(int(non_missing.nunique()), len(non_missing))
        if unique_ratio <= self.config.low_cardinality_threshold:
            return PhysicalType.CATEGORY
        if pdt.is_string_dtype(series) or pdt.is_object_dtype(series):
            return PhysicalType.STRING
        return PhysicalType.MIXED

    def _numeric_stats(self, numeric: pd.Series) -> NumericStats:
        clean = numeric.dropna()
        if clean.empty:
            return NumericStats()
        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            outlier_mask = pd.Series([False] * len(clean), index=clean.index)
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (clean < lower) | (clean > upper)
        outlier_count = int(outlier_mask.sum())
        return NumericStats(
            minimum=rounded(float(clean.min())),
            maximum=rounded(float(clean.max())),
            mean=rounded(float(clean.mean())),
            median=rounded(float(clean.median())),
            std=rounded(float(clean.std())) if len(clean) > 1 else 0.0,
            q1=rounded(q1),
            q3=rounded(q3),
            zero_count=int((clean == 0).sum()),
            negative_count=int((clean < 0).sum()),
            outlier_count=outlier_count,
            outlier_rate=safe_ratio(outlier_count, len(clean)),
        )

    def _datetime_stats(self, parsed: pd.Series, parse_success_rate: float) -> DatetimeStats:
        clean = parsed.dropna()
        if clean.empty:
            return DatetimeStats(parse_success_rate=parse_success_rate)
        minimum = clean.min()
        maximum = clean.max()
        span = maximum - minimum
        return DatetimeStats(
            parse_success_rate=parse_success_rate,
            minimum=to_jsonable(minimum),
            maximum=to_jsonable(maximum),
            time_span_days=int(span.days),
        )

    def _text_stats(self, series: pd.Series) -> TextStats:
        clean = series.dropna().astype(str)
        if clean.empty:
            return TextStats()
        lengths = clean.str.len()
        delimiter_hints = [
            delimiter
            for delimiter in [";", "/", "|", ","]
            if (clean.str.contains(rf"\{delimiter}", regex=True).mean() or 0) >= 0.20
        ]
        empty_rate = safe_ratio(int((clean.str.strip() == "").sum()), len(clean))
        return TextStats(
            average_length=rounded(float(lengths.mean())),
            maximum_length=int(lengths.max()),
            empty_string_rate=empty_rate,
            delimiter_hints=delimiter_hints,
        )
