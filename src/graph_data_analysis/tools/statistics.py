"""Statistical pandas tools used by the executor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import rounded, safe_ratio, to_jsonable
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def quality_check(dataframe: pd.DataFrame, step: AnalysisPlanStep) -> ToolExecutionOutput:
    fields = _step_fields(step) or list(dataframe.columns)
    field_results: dict[str, Any] = {}
    valid_row_counts: list[int] = []
    for field in fields:
        series = dataframe[field]
        missing_count = int(series.isna().sum())
        valid_count = int(series.notna().sum())
        valid_row_counts.append(valid_count)
        field_result: dict[str, Any] = {
            "missing_count": missing_count,
            "missing_rate": safe_ratio(missing_count, len(series)),
            "valid_count": valid_count,
            "unique_count": int(series.nunique(dropna=True)),
            "unique_ratio": safe_ratio(int(series.nunique(dropna=True)), valid_count),
        }
        numeric = pd.to_numeric(series, errors="coerce")
        numeric_valid = numeric.dropna()
        if not numeric_valid.empty:
            outlier_count, lower_bound, upper_bound = iqr_outliers(numeric_valid)
            field_result["numeric_quality"] = {
                "minimum": rounded(numeric_valid.min()),
                "maximum": rounded(numeric_valid.max()),
                "mean": rounded(numeric_valid.mean()),
                "median": rounded(numeric_valid.median()),
                "outlier_count": outlier_count,
                "outlier_rate": safe_ratio(outlier_count, int(numeric_valid.shape[0])),
                "iqr_lower_bound": rounded(lower_bound),
                "iqr_upper_bound": rounded(upper_bound),
            }
        field_results[field] = field_result
    return ToolExecutionOutput(
        valid_row_count=min(valid_row_counts) if valid_row_counts else int(dataframe.shape[0]),
        result={"fields": field_results},
    )


def descriptive_stats(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    fields = _step_fields(step)
    metric_results = {
        field: numeric_summary(dataframe[field])
        for field in step.metric_fields
        if field in dataframe.columns
    }
    dimension_results = {
        field: top_values(dataframe[field], config)
        for field in step.dimension_fields
        if field in dataframe.columns
    }
    valid_row_count = (
        int(dataframe[fields].dropna(how="all").shape[0])
        if fields
        else int(dataframe.shape[0])
    )
    return ToolExecutionOutput(
        valid_row_count=valid_row_count,
        result={
            "metrics": metric_results,
            "dimensions": dimension_results,
        },
    )


def distribution_summary(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    metric_results: dict[str, Any] = {}
    valid_counts: list[int] = []
    for metric in step.metric_fields:
        numeric = pd.to_numeric(dataframe[metric], errors="coerce").dropna()
        valid_counts.append(int(numeric.shape[0]))
        summary = numeric_summary(dataframe[metric])
        summary["histogram"] = histogram(numeric, bins=config.histogram_bins)
        metric_results[metric] = summary
    return ToolExecutionOutput(
        valid_row_count=max(valid_counts) if valid_counts else 0,
        result={"metrics": metric_results},
    )


def outlier_sensitivity(dataframe: pd.DataFrame, step: AnalysisPlanStep) -> ToolExecutionOutput:
    metric_results: dict[str, Any] = {}
    valid_counts: list[int] = []
    for metric in step.metric_fields:
        numeric = pd.to_numeric(dataframe[metric], errors="coerce").dropna()
        valid_counts.append(int(numeric.shape[0]))
        if numeric.empty:
            metric_results[metric] = {"count": 0}
            continue
        outlier_count, lower_bound, upper_bound = iqr_outliers(numeric)
        filtered = numeric[(numeric >= lower_bound) & (numeric <= upper_bound)]
        original_mean = rounded(numeric.mean())
        filtered_mean = rounded(filtered.mean())
        mean_change = None
        if original_mean not in (None, 0) and filtered_mean is not None:
            mean_change = rounded((filtered_mean - original_mean) / original_mean)
        metric_results[metric] = {
            "original_count": int(numeric.shape[0]),
            "filtered_count": int(filtered.shape[0]),
            "outlier_count": outlier_count,
            "outlier_rate": safe_ratio(outlier_count, int(numeric.shape[0])),
            "iqr_lower_bound": rounded(lower_bound),
            "iqr_upper_bound": rounded(upper_bound),
            "original_mean": original_mean,
            "filtered_mean": filtered_mean,
            "relative_mean_change": mean_change,
            "original_median": rounded(numeric.median()),
            "filtered_median": rounded(filtered.median()),
        }
    return ToolExecutionOutput(
        valid_row_count=max(valid_counts) if valid_counts else 0,
        result={"metrics": metric_results},
    )


def numeric_summary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return {
            "count": 0,
            "missing_count": int(series.isna().sum()),
            "missing_rate": safe_ratio(int(series.isna().sum()), int(series.shape[0])),
        }
    return {
        "count": int(valid.shape[0]),
        "missing_count": int(numeric.isna().sum()),
        "missing_rate": safe_ratio(int(numeric.isna().sum()), int(series.shape[0])),
        "minimum": rounded(valid.min()),
        "maximum": rounded(valid.max()),
        "mean": rounded(valid.mean()),
        "median": rounded(valid.median()),
        "std": rounded(valid.std()),
        "q1": rounded(valid.quantile(0.25)),
        "q3": rounded(valid.quantile(0.75)),
    }


def top_values(series: pd.Series, config: AnalysisExecutorConfig) -> list[dict[str, Any]]:
    counts = series.value_counts(dropna=False).head(config.max_group_count)
    return [
        {
            "value": to_jsonable(value),
            "count": int(count),
            "ratio": safe_ratio(int(count), int(series.shape[0])),
        }
        for value, count in counts.items()
    ]


def histogram(series: pd.Series, *, bins: int) -> list[dict[str, Any]]:
    if series.empty:
        return []
    if series.nunique(dropna=True) <= 1:
        value = rounded(series.iloc[0])
        return [{"left": value, "right": value, "count": int(series.shape[0])}]
    counts, edges = np.histogram(series.astype(float), bins=bins)
    return [
        {
            "left": rounded(float(edges[index])),
            "right": rounded(float(edges[index + 1])),
            "count": int(count),
        }
        for index, count in enumerate(counts)
    ]


def iqr_outliers(series: pd.Series) -> tuple[int, float, float]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if math.isclose(iqr, 0.0):
        return 0, q1, q3
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    count = int(((series < lower_bound) | (series > upper_bound)).sum())
    return count, lower_bound, upper_bound


def _step_fields(step: AnalysisPlanStep) -> list[str]:
    return list(
        dict.fromkeys(
            [
                *step.input_fields,
                *step.metric_fields,
                *step.dimension_fields,
                *step.time_fields,
                *(condition.field for condition in step.filters),
            ]
        )
    )
