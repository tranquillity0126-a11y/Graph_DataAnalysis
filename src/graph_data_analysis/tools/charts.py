"""Chart data generation tools."""

from __future__ import annotations

import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import clean_records, rounded, to_jsonable
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput
from graph_data_analysis.tools.statistics import histogram


def topn_bar_chart(dataframe: pd.DataFrame, step: AnalysisPlanStep) -> ToolExecutionOutput:
    metric = step.metric_fields[0]
    frame = dataframe[[metric, *step.dimension_fields, *step.time_fields]].copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=[metric])
    label_field = step.dimension_fields[0] if step.dimension_fields else None
    rows: list[dict] = []
    if label_field:
        grouped = frame.groupby(label_field, dropna=False, sort=False)[metric]
        for label, values in grouped:
            rows.append(
                {
                    "label": to_jsonable(label),
                    metric: rounded(values.sum()),
                    "mean": rounded(values.mean()),
                    "row_count": int(values.shape[0]),
                }
            )
    else:
        label = _filter_label(step) or "selected_rows"
        rows.append(
            {
                "label": label,
                metric: rounded(frame[metric].sum()),
                "mean": rounded(frame[metric].mean()),
                "row_count": int(frame.shape[0]),
            }
        )

    sort_order = step.sort_order
    if sort_order or step.limit is not None:
        if sort_order not in {"asc", "desc"}:
            sort_order = "desc"
        rows.sort(
            key=lambda item: float(item.get(metric) or 0),
            reverse=sort_order == "desc",
        )
    total_chart_rows = len(rows)
    if step.limit is not None:
        rows = rows[: step.limit]

    return ToolExecutionOutput(
        valid_row_count=int(frame.shape[0]),
        result={
            "chart_type": "bar",
            "metric": metric,
            "dimension": label_field,
            "filters": [condition.model_dump(mode="json") for condition in step.filters],
            "limit": step.limit,
            "sort_order": sort_order,
            "total_chart_rows": total_chart_rows,
            "truncated": step.limit is not None and total_chart_rows > len(rows),
            "rows": clean_records(rows),
        },
    )


def histogram_chart(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    metric = step.metric_fields[0]
    numeric = pd.to_numeric(dataframe[metric], errors="coerce").dropna()
    bins = step.parameters.get("bins") or config.histogram_bins
    try:
        bins = int(bins)
    except (TypeError, ValueError):
        bins = config.histogram_bins
    buckets = histogram(numeric, bins=max(1, bins))
    return ToolExecutionOutput(
        valid_row_count=int(numeric.shape[0]),
        result={
            "chart_type": "histogram",
            "metric": metric,
            "bins": buckets,
            "row_count": int(dataframe.shape[0]),
            "valid_row_count": int(numeric.shape[0]),
        },
    )


def _filter_label(step: AnalysisPlanStep) -> str | None:
    if not step.filters:
        return None
    return " & ".join(str(condition.value) for condition in step.filters)
