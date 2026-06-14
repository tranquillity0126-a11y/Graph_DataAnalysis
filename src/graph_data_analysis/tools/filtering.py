"""Filtering tools and shared filter helpers."""

from __future__ import annotations

import pandas as pd

from graph_data_analysis.dataset_intelligence.utils import clean_records
from graph_data_analysis.schemas.planning import AnalysisPlanStep, FilterCondition
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def apply_filters(dataframe: pd.DataFrame, filters: list[FilterCondition]) -> pd.DataFrame:
    """Apply deterministic filter conditions to a DataFrame."""

    frame = dataframe
    for condition in filters:
        field = condition.field
        if field not in frame.columns:
            continue
        operator = condition.operator.lower()
        value = condition.value
        series = frame[field]
        if operator == "contains":
            mask = series.astype(str).str.contains(str(value), case=False, na=False, regex=False)
        elif operator in {"eq", "=", "=="}:
            mask = series.astype(str).str.casefold() == str(value).casefold()
        elif operator == "in" and isinstance(value, list):
            values = {str(item).casefold() for item in value}
            mask = series.astype(str).str.casefold().isin(values)
        elif operator in {"gt", "gte", "lt", "lte"}:
            numeric = pd.to_numeric(series, errors="coerce")
            threshold = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(threshold):
                continue
            if operator == "gt":
                mask = numeric > threshold
            elif operator == "gte":
                mask = numeric >= threshold
            elif operator == "lt":
                mask = numeric < threshold
            else:
                mask = numeric <= threshold
        else:
            continue
        frame = frame[mask]
    return frame


def filter_records(dataframe: pd.DataFrame, step: AnalysisPlanStep) -> ToolExecutionOutput:
    """Return a compact filtered row table."""

    selected_fields = [
        field
        for field in dict.fromkeys(
            [
                *step.input_fields,
                *step.metric_fields,
                *step.dimension_fields,
                *step.time_fields,
            ]
        )
        if field in dataframe.columns
    ]
    if not selected_fields:
        selected_fields = list(dataframe.columns)
    limit = step.limit or 20
    rows = dataframe[selected_fields].head(limit).to_dict(orient="records")
    return ToolExecutionOutput(
        valid_row_count=int(dataframe.shape[0]),
        result={
            "filters": [condition.model_dump(mode="json") for condition in step.filters],
            "returned_rows": min(limit, int(dataframe.shape[0])),
            "total_matched_rows": int(dataframe.shape[0]),
            "rows": clean_records(rows),
            "truncated": int(dataframe.shape[0]) > limit,
        },
    )
