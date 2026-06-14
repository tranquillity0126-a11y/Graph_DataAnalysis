"""Time-series aggregation tools."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import rounded, to_jsonable
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def time_series(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    time_field = step.time_fields[0]
    dimension_fields = step.dimension_fields[:1]
    frame = dataframe[[time_field, *step.metric_fields, *dimension_fields]].copy()
    time_buckets, valid_time_mask, frequency = time_bucket_series(frame[time_field])
    frame = frame.loc[valid_time_mask].copy()
    if frame.empty:
        return ToolExecutionOutput(
            valid_row_count=0,
            result={},
            warnings=[f"{time_field} could not be parsed as datetime for any row."],
        )
    frame["_time_bucket"] = time_buckets.loc[frame.index]
    buckets = aggregate_time_buckets(frame, step.metric_fields)
    series: list[dict[str, Any]] = []
    group_truncated = False
    if dimension_fields:
        dimension = dimension_fields[0]
        group_sizes = frame.groupby(dimension, dropna=False).size().sort_values(ascending=False)
        selected_groups = list(group_sizes.head(config.max_group_count).index)
        group_truncated = int(group_sizes.shape[0]) > config.max_group_count
        grouped_frame = frame[frame[dimension].isin(selected_groups)]
        series = aggregate_time_buckets(
            grouped_frame,
            step.metric_fields,
            dimension=dimension,
        )
    truncated = len(buckets) > config.max_time_buckets
    result = {
        "time_field": time_field,
        "metrics": step.metric_fields,
        "frequency": frequency,
        "chart_type": step.chart_type or step.parameters.get("chart_type"),
        "buckets": buckets[: config.max_time_buckets],
        "truncated": truncated or group_truncated,
        "truncated_time_buckets": truncated,
        "truncated_groups": group_truncated,
    }
    if dimension_fields:
        result.update(
            {
                "dimension_field": dimension_fields[0],
                "series": series[: config.max_time_buckets * config.max_group_count],
            }
        )
    return ToolExecutionOutput(
        valid_row_count=int(frame.shape[0]),
        result=result,
    )


def aggregate_time_buckets(
    frame: pd.DataFrame,
    metrics: list[str],
    *,
    dimension: str | None = None,
) -> list[dict[str, Any]]:
    group_fields: str | list[str] = "_time_bucket" if dimension is None else ["_time_bucket", dimension]
    buckets: list[dict[str, Any]] = []
    grouped = frame.groupby(group_fields, dropna=False, sort=True)
    for key, group in grouped:
        if dimension is None:
            bucket = key
            row: dict[str, Any] = {
                "time_bucket": str(bucket),
                "row_count": int(group.shape[0]),
            }
        else:
            bucket, dimension_value = key
            row = {
                "time_bucket": str(bucket),
                "dimension_value": to_jsonable(dimension_value),
                "row_count": int(group.shape[0]),
            }
        for metric in metrics:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[metric] = {
                "count": int(numeric.shape[0]),
                "sum": rounded(numeric.sum()),
                "mean": rounded(numeric.mean()),
                "median": rounded(numeric.median()),
            }
        buckets.append(row)
    return buckets


def time_bucket_series(series: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric_valid = numeric.dropna()
    if not numeric_valid.empty and numeric_valid.between(1800, 2200).all() and np.allclose(numeric_valid, numeric_valid.round()):
        buckets = numeric.round().astype("Int64").astype(str)
        return buckets, numeric.notna(), "year"

    parsed = pd.to_datetime(series, errors="coerce")
    buckets = parsed.dt.to_period("M").astype(str)
    return buckets, parsed.notna(), "month"
