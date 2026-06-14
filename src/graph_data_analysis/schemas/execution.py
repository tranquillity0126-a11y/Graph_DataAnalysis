"""Schemas for the Analysis Executor Agent."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import Field

from graph_data_analysis.schemas.common import StrictBaseModel
from graph_data_analysis.schemas.dataset import EvidenceItem
from graph_data_analysis.schemas.planning import PlanOperation


class StepExecutionStatus(str, Enum):
    """Execution status for a single plan step."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class ExecutionStatus(str, Enum):
    """Overall status for executing an analysis plan."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class ExecutionFailureCategory(str, Enum):
    """High-level failure category used for planner repair."""

    FIELD_NOT_FOUND = "field_not_found"
    PARAMETER_INVALID = "parameter_invalid"
    UNSUPPORTED_TOOL = "unsupported_tool"
    EMPTY_RESULT = "empty_result"
    INSUFFICIENT_SAMPLE = "insufficient_sample"
    SEMANTIC_MISMATCH = "semantic_mismatch"
    DATA_LOADING = "data_loading"
    UNKNOWN = "unknown"


class StepValidationIssue(StrictBaseModel):
    """One deterministic validation issue for an executed step."""

    issue_type: str
    message: str
    step_id: str | None = None
    field: str | None = None


class StepValidationResult(StrictBaseModel):
    """Validation result for one executed step."""

    is_valid: bool
    issues: list[StepValidationIssue] = Field(default_factory=list)


class StepExecutionResult(StrictBaseModel):
    """Structured result from executing one plan step."""

    step_id: str
    tool_name: str | None = None
    operation: PlanOperation
    status: StepExecutionStatus
    input_fields: list[str] = Field(default_factory=list)
    row_count: int = 0
    valid_row_count: int = 0
    result: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    validation: StepValidationResult | None = None
    evidence_id: str | None = None


class ExecutionFailureDiagnosis(StrictBaseModel):
    """Structured diagnosis for one failed execution."""

    category: ExecutionFailureCategory = ExecutionFailureCategory.UNKNOWN
    reason: str
    repair_hint: str
    retryable: bool = True
    suggested_fields: list[str] = Field(default_factory=list)
    suggested_filters: list[str] = Field(default_factory=list)


class ExecutionFailureReport(StrictBaseModel):
    """Failure packet returned to the planner when execution fails."""

    execution_id: str
    plan_id: str
    failed_step_id: str | None = None
    failed_tool_name: str | None = None
    failed_operation: str | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    validation_issues: list[StepValidationIssue] = Field(default_factory=list)
    diagnosis: ExecutionFailureDiagnosis


class AnalysisExecutionOutput(StrictBaseModel):
    """Complete output from the Analysis Executor Agent."""

    execution_id: str
    plan_id: str
    status: ExecutionStatus
    step_results: list[StepExecutionResult] = Field(default_factory=list)
    new_evidence: list[EvidenceItem] = Field(default_factory=list)
    failure_report: ExecutionFailureReport | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_by: str = "analysis_executor_agent"
