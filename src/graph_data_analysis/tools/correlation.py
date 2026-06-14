"""Correlation analysis tool."""

from __future__ import annotations

import itertools

import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import rounded
from graph_data_analysis.schemas.planning import AnalysisPlanStep
from graph_data_analysis.tools.schemas import ToolExecutionOutput


def correlation_analysis(dataframe: pd.DataFrame, step: AnalysisPlanStep, config: AnalysisExecutorConfig) -> ToolExecutionOutput:
    pairs: list[dict] = []
    warnings: list[str] = []
    for left, right in itertools.combinations(step.metric_fields, 2):
        pair_frame = dataframe[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
        sample_count = int(pair_frame.shape[0])
        if sample_count < config.minimum_sample_size:
            warnings.append(f"{left} and {right} have only {sample_count} valid paired rows.")
            continue
        ranked = pair_frame[[left, right]].rank(method="average")
        pairs.append(
            {
                "left_field": left,
                "right_field": right,
                "sample_count": sample_count,
                "pearson": rounded(pair_frame[left].corr(pair_frame[right], method="pearson")),
                "spearman": rounded(ranked[left].corr(ranked[right], method="pearson")),
            }
        )
    return ToolExecutionOutput(
        valid_row_count=max((pair["sample_count"] for pair in pairs), default=0),
        result={"pairs": pairs},
        warnings=warnings,
    )
