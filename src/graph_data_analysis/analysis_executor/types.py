"""Internal types and config for the Analysis Executor Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import (
    AnalysisExecutionOutput,
    StepExecutionResult,
    StepValidationResult,
)
from graph_data_analysis.schemas.planning import AnalysisPlan


@dataclass(slots=True)
class AnalysisExecutorConfig:
    """Runtime knobs for deterministic plan execution."""

    minimum_sample_size: int = 3
    ranking_limit: int = 10
    max_group_count: int = 25
    max_time_buckets: int = 60
    histogram_bins: int = 10
    stop_on_step_failure: bool = True


class ExecutorGraphState(TypedDict, total=False):
    """State carried inside the Analysis Executor LangGraph subgraph."""

    dataset_path: str
    sheet_name: str | None
    dataset_intelligence: DatasetIntelligenceOutput
    analysis_plan: AnalysisPlan
    dataframe: Any
    current_step_index: int
    current_step_result: StepExecutionResult
    current_validation: StepValidationResult
    step_results: list[StepExecutionResult]
    new_evidence: list[EvidenceItem]
    execution_output: AnalysisExecutionOutput
    failed: bool
    errors: list[str]
    warnings: list[str]
