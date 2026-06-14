"""Deterministic validation for executed analysis steps."""

from __future__ import annotations

import math
from typing import Any

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.schemas.execution import (
    StepExecutionResult,
    StepExecutionStatus,
    StepValidationIssue,
    StepValidationResult,
)
from graph_data_analysis.schemas.planning import PlanOperation


class StepResultValidator:
    """Validate that an executed step produced usable structured output."""

    def __init__(self, config: AnalysisExecutorConfig | None = None) -> None:
        self.config = config or AnalysisExecutorConfig()

    def validate(self, step_result: StepExecutionResult) -> StepValidationResult:
        issues: list[StepValidationIssue] = []
        if step_result.status != StepExecutionStatus.SUCCESS:
            issues.append(
                StepValidationIssue(
                    issue_type="step_failed",
                    message="Step execution did not complete successfully.",
                    step_id=step_result.step_id,
                )
            )
        if step_result.row_count <= 0:
            issues.append(
                StepValidationIssue(
                    issue_type="empty_dataset",
                    message="Step was executed against an empty dataset.",
                    step_id=step_result.step_id,
                )
            )
        if step_result.status == StepExecutionStatus.SUCCESS and not step_result.result:
            issues.append(
                StepValidationIssue(
                    issue_type="empty_result",
                    message="Step result is empty.",
                    step_id=step_result.step_id,
                )
            )
        if self._contains_non_finite(step_result.result):
            issues.append(
                StepValidationIssue(
                    issue_type="non_finite_result",
                    message="Step result contains NaN or infinite values.",
                    step_id=step_result.step_id,
                )
            )
        issues.extend(self._operation_specific_issues(step_result))
        return StepValidationResult(is_valid=not issues, issues=issues)

    def _operation_specific_issues(self, step_result: StepExecutionResult) -> list[StepValidationIssue]:
        issues: list[StepValidationIssue] = []
        if step_result.status != StepExecutionStatus.SUCCESS:
            return issues
        if step_result.operation == PlanOperation.CORRELATION:
            pairs = step_result.result.get("pairs", [])
            if not pairs:
                issues.append(
                    self._issue(step_result, "missing_correlation_pairs", "Correlation result has no metric pairs.")
                )
            for pair in pairs:
                sample_count = int(pair.get("sample_count") or 0)
                if sample_count < self.config.minimum_sample_size:
                    issues.append(
                        self._issue(
                            step_result,
                            "insufficient_sample_size",
                            f"Correlation pair has only {sample_count} valid rows.",
                        )
                    )
        if step_result.operation == PlanOperation.GROUP_COMPARE and not step_result.result.get("groups"):
            issues.append(self._issue(step_result, "missing_groups", "Group comparison result has no groups."))
        if step_result.operation == PlanOperation.TIME_SERIES and not step_result.result.get("buckets"):
            issues.append(self._issue(step_result, "missing_time_buckets", "Time-series result has no time buckets."))
        if step_result.operation == PlanOperation.RANKING:
            if not step_result.result.get("top") and not step_result.result.get("bottom"):
                issues.append(self._issue(step_result, "missing_ranked_rows", "Ranking result has no ranked rows."))
        if step_result.operation == PlanOperation.CHART and not step_result.result.get("rows"):
            if not step_result.result.get("bins"):
                issues.append(self._issue(step_result, "missing_chart_rows", "Chart result has no rows or bins."))
        if step_result.operation == PlanOperation.FILTER and not step_result.result.get("rows"):
            issues.append(self._issue(step_result, "missing_filtered_rows", "Filter result has no rows."))
        if step_result.operation == PlanOperation.AGGREGATION and not step_result.result.get("rows"):
            issues.append(self._issue(step_result, "missing_aggregation_rows", "Aggregation result has no rows."))
        return issues

    def _contains_non_finite(self, value: Any) -> bool:
        if isinstance(value, float):
            return math.isnan(value) or math.isinf(value)
        if isinstance(value, dict):
            return any(self._contains_non_finite(item) for item in value.values())
        if isinstance(value, list):
            return any(self._contains_non_finite(item) for item in value)
        return False

    def _issue(self, step_result: StepExecutionResult, issue_type: str, message: str) -> StepValidationIssue:
        return StepValidationIssue(
            issue_type=issue_type,
            message=message,
            step_id=step_result.step_id,
        )
