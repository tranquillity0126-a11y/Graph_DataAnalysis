"""Internal types and config for the Analysis Planner Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput
from graph_data_analysis.schemas.planning import (
    AnalysisPlannerOutput,
    DraftAnalysisPlan,
    IntentFieldSelection,
    PlanValidationResult,
)


@dataclass(slots=True)
class AnalysisPlannerConfig:
    """Runtime knobs for planning and validation."""

    max_plan_attempts: int = 3
    max_plan_steps: int = 6
    max_selected_metrics: int = 4
    max_selected_dimensions: int = 3
    max_selected_time_fields: int = 2


class PlannerGraphState(TypedDict, total=False):
    """State carried inside the Analysis Planner LangGraph subgraph."""

    user_question: str
    dataset_intelligence: DatasetIntelligenceOutput
    intent_selection: IntentFieldSelection
    draft_plan: DraftAnalysisPlan
    validation_result: PlanValidationResult
    planner_output: AnalysisPlannerOutput
    attempts: int
    validation_errors: list[dict[str, Any]]
    fallback_used: bool
    errors: list[str]
    warnings: list[str]
