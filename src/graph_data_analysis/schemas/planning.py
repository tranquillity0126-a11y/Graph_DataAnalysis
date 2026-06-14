"""Schemas for the Analysis Planner Agent."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from graph_data_analysis.schemas.common import EvidenceType, StrictBaseModel


class AnalysisType(str, Enum):
    """High-level intent category for an analysis plan."""

    OVERVIEW = "overview"
    RELATIONSHIP = "relationship_analysis"
    GROUP_COMPARISON = "group_comparison"
    TIME_TREND = "time_trend"
    RANKING = "ranking"
    DISTRIBUTION = "distribution"
    DATA_QUALITY = "data_quality"
    VISUALIZATION = "visualization"
    UNKNOWN = "unknown"


class PlanOperation(str, Enum):
    """Executor-supported operation families."""

    QUALITY_CHECK = "quality_check"
    DESCRIPTIVE_STATS = "descriptive_stats"
    CORRELATION = "correlation"
    GROUP_COMPARE = "group_compare"
    TIME_SERIES = "time_series"
    RANKING = "ranking"
    DISTRIBUTION = "distribution"
    OUTLIER_SENSITIVITY = "outlier_sensitivity"
    CHART = "chart"
    FILTER = "filter"
    AGGREGATION = "aggregation"


class PlannerStatus(str, Enum):
    """Final planning status."""

    VALID = "valid"
    FALLBACK = "fallback"
    FAILED = "failed"


class IntentFieldSelection(StrictBaseModel):
    """LLM or heuristic interpretation of the user's analysis request."""

    analysis_goal: str
    analysis_type: AnalysisType
    operation_hint: str | None = None
    user_intent_summary: str
    primary_metrics: list[str] = Field(default_factory=list)
    secondary_metrics: list[str] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list)
    time_fields: list[str] = Field(default_factory=list)
    label_fields: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    chart_type: str | None = None
    limit: int | None = None
    sort_order: str | None = None
    quality_risks: list[str] = Field(default_factory=list)
    reasoning: str | None = None


class FilterCondition(StrictBaseModel):
    """A deterministic row filter selected by the planner."""

    field: str
    operator: str = "contains"
    value: Any


class AnalysisPlanStep(StrictBaseModel):
    """One executable plan step."""

    step_id: str
    tool_name: str | None = None
    operation: PlanOperation
    purpose: str
    dataset_ref: str | None = None
    input_fields: list[str] = Field(default_factory=list)
    metric_fields: list[str] = Field(default_factory=list)
    dimension_fields: list[str] = Field(default_factory=list)
    time_fields: list[str] = Field(default_factory=list)
    filters: list[FilterCondition] = Field(default_factory=list)
    chart_type: str | None = None
    limit: int | None = None
    sort_order: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    method: str
    quality_handling: str | None = None
    expected_output: str
    expected_evidence_type: EvidenceType = EvidenceType.ANALYSIS_RESULT


class DraftAnalysisPlan(StrictBaseModel):
    """Candidate plan before deterministic validation."""

    analysis_goal: str
    analysis_type: AnalysisType
    steps: list[AnalysisPlanStep] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    quality_notes: list[str] = Field(default_factory=list)
    fallback_strategy: str | None = None
    created_by: str = "analysis_planner_agent"


class PlanValidationIssue(StrictBaseModel):
    """One deterministic validation finding."""

    issue_type: str
    message: str
    step_id: str | None = None
    field: str | None = None
    repair_suggestion: str | None = None


class PlanValidationResult(StrictBaseModel):
    """Result of validating a draft plan."""

    is_valid: bool
    issues: list[PlanValidationIssue] = Field(default_factory=list)
    attempt: int = 0


class AnalysisPlan(StrictBaseModel):
    """Validated plan consumed by the Analysis Executor Agent."""

    plan_id: str
    analysis_goal: str
    analysis_type: AnalysisType
    selected_fields: dict[str, list[str]] = Field(default_factory=dict)
    steps: list[AnalysisPlanStep] = Field(default_factory=list)
    quality_notes: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    fallback_strategy: str | None = None
    validation: PlanValidationResult
    status: PlannerStatus
    created_by: str = "analysis_planner_agent"


class AnalysisPlannerOutput(StrictBaseModel):
    """Complete output of the Analysis Planner Agent."""

    plan: AnalysisPlan | None = None
    intent_selection: IntentFieldSelection | None = None
    draft_plan: DraftAnalysisPlan | None = None
    validation_result: PlanValidationResult | None = None
    attempts: int = 0
    status: PlannerStatus = PlannerStatus.FAILED
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
