"""Ranking tools."""

from __future__ import annotations

import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import clean_records
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def ranking(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    metric = step.metric_fields[0]
    display_fields = list(dict.fromkeys([metric, *step.dimension_fields, *step.time_fields]))
    frame = dataframe[display_fields].copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=[metric])
    limit = step.limit or config.ranking_limit
    top = frame.sort_values(metric, ascending=False).head(limit)
    bottom = frame.sort_values(metric, ascending=True).head(limit)
    primary = bottom if step.sort_order == "asc" else top
    return ToolExecutionOutput(
        valid_row_count=int(frame.shape[0]),
        result={
            "metric": metric,
            "top": clean_records(top.to_dict(orient="records")),
            "bottom": clean_records(bottom.to_dict(orient="records")),
            "primary": clean_records(primary.to_dict(orient="records")),
            "limit": limit,
            "sort_order": step.sort_order or "desc",
        },
    )
