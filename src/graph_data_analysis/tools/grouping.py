"""Grouping and aggregation tools."""

from __future__ import annotations

from typing import Any

import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import clean_records, rounded, to_jsonable
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def group_compare(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    dimension = step.dimension_fields[0]
    frame = dataframe[[dimension, *step.metric_fields]].copy()
    group_sizes = frame.groupby(dimension, dropna=False).size().sort_values(ascending=False)
    selected_groups = list(group_sizes.head(config.max_group_count).index)
    frame = frame[frame[dimension].isin(selected_groups)]
    rows: list[dict[str, Any]] = []
    for group_value, group in frame.groupby(dimension, dropna=False):
        row: dict[str, Any] = {
            "group_value": to_jsonable(group_value),
            "row_count": int(group.shape[0]),
        }
        for metric in step.metric_fields:
            numeric = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[metric] = {
                "count": int(numeric.shape[0]),
                "missing_count": int(group[metric].isna().sum()),
                "sum": rounded(numeric.sum()),
                "mean": rounded(numeric.mean()),
                "median": rounded(numeric.median()),
                "minimum": rounded(numeric.min()),
                "maximum": rounded(numeric.max()),
            }
        rows.append(row)
    rows.sort(key=lambda item: item["row_count"], reverse=True)
    return ToolExecutionOutput(
        valid_row_count=int(frame.shape[0]),
        result={
            "dimension": dimension,
            "metrics": step.metric_fields,
            "groups": rows,
            "truncated": int(group_sizes.shape[0]) > config.max_group_count,
        },
    )


def aggregation_table(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    dimensions = step.dimension_fields
    metrics = step.metric_fields
    aggregation = str(step.parameters.get("aggregation") or "sum").lower()
    if aggregation not in {"sum", "mean", "median", "count"}:
        aggregation = "sum"

    frame = dataframe[[*dimensions, *metrics]].copy()
    group_sizes = frame.groupby(dimensions, dropna=False).size().sort_values(ascending=False)
    selected_groups = group_sizes.head(config.max_group_count).reset_index()[dimensions]
    if not selected_groups.empty:
        marker = selected_groups.assign(_keep=True)
        frame = frame.merge(marker, on=dimensions, how="inner").drop(columns=["_keep"])

    grouped = frame.groupby(dimensions, dropna=False)
    if aggregation == "count":
        result_frame = grouped.size().reset_index(name="row_count")
    else:
        numeric_frame = frame.copy()
        for metric in metrics:
            numeric_frame[metric] = pd.to_numeric(numeric_frame[metric], errors="coerce")
        result_frame = getattr(numeric_frame.groupby(dimensions, dropna=False)[metrics], aggregation)().reset_index()
        result_frame["row_count"] = grouped.size().values

    rows = clean_records(result_frame.to_dict(orient="records"))
    return ToolExecutionOutput(
        valid_row_count=int(frame.shape[0]),
        result={
            "dimensions": dimensions,
            "metrics": metrics,
            "aggregation": aggregation,
            "rows": rows,
            "truncated": int(group_sizes.shape[0]) > config.max_group_count,
        },
    )
