"""Deterministic validation for analysis plans."""

from __future__ import annotations

from graph_data_analysis.analysis_planner.types import AnalysisPlannerConfig
from graph_data_analysis.schemas.dataset import ColumnCapabilities, DatasetIntelligenceOutput
from graph_data_analysis.schemas.planning import (
    DraftAnalysisPlan,
    PlanOperation,
    PlanValidationIssue,
    PlanValidationResult,
)
from graph_data_analysis.tools.registry import get_tool_by_name


class PlanValidator:
    """Validate that a draft plan is executable under dataset constraints."""

    def __init__(self, config: AnalysisPlannerConfig | None = None) -> None:
        self.config = config or AnalysisPlannerConfig()

    def validate(
        self,
        draft_plan: DraftAnalysisPlan,
        dataset_intelligence: DatasetIntelligenceOutput,
        *,
        attempt: int,
    ) -> PlanValidationResult:
        issues: list[PlanValidationIssue] = []
        capability_matrix = dataset_intelligence.capability_matrix
        constraints = dataset_intelligence.analysis_constraints
        if capability_matrix is None or constraints is None:
            return PlanValidationResult(
                is_valid=False,
                attempt=attempt,
                issues=[
                    self._issue(
                        None,
                        "missing_dataset_constraints",
                        "Dataset intelligence output does not include capabilities or constraints.",
                        suggestion="Rerun dataset intelligence or return a conservative descriptive_stats plan.",
                    )
                ],
            )

        capabilities = capability_matrix.columns
        excluded = set(constraints.excluded_columns)

        if not draft_plan.steps:
            issues.append(
                self._issue(
                    None,
                    "empty_plan",
                    "Plan must contain at least one executable step.",
                    suggestion="Create one to three steps using tool_name values from the tool registry.",
                )
            )
        if len(draft_plan.steps) > self.config.max_plan_steps:
            issues.append(
                self._issue(
                    None,
                    "too_many_steps",
                    f"Plan has {len(draft_plan.steps)} steps; max is {self.config.max_plan_steps}.",
                    suggestion=f"Keep only the most relevant {self.config.max_plan_steps} executable tool steps.",
                )
            )

        step_ids = [step.step_id for step in draft_plan.steps]
        if len(step_ids) != len(set(step_ids)):
            issues.append(
                self._issue(
                    None,
                    "duplicate_step_id",
                    "Plan step ids must be unique.",
                    suggestion="Rename steps to step_001, step_002, ... with no duplicates.",
                )
            )

        for step in draft_plan.steps:
            issues.extend(self._validate_step(step, capabilities, excluded))

        if constraints.required_cleaning_steps and not self._has_quality_check(draft_plan):
            issues.append(
                self._issue(
                    None,
                    "missing_quality_check",
                    "Dataset requires cleaning or caution, but plan has no quality_check step.",
                    suggestion="Add a quality_check step before the main analysis using the selected fields.",
                )
            )

        return PlanValidationResult(
            is_valid=not issues,
            issues=issues,
            attempt=attempt,
        )

    def _validate_step(
        self,
        step,
        capabilities: dict[str, ColumnCapabilities],
        excluded: set[str],
    ) -> list[PlanValidationIssue]:
        issues: list[PlanValidationIssue] = []
        all_step_fields = self._all_step_fields(step)
        for field in all_step_fields:
            if field not in capabilities:
                issues.append(
                    self._issue(
                        step.step_id,
                        "unknown_field",
                        f"Field {field} does not exist in the capability matrix.",
                        field=field,
                        suggestion="Choose only fields from planner_context.column_context or capability_matrix.",
                    )
                )
            elif field in excluded and step.operation != PlanOperation.QUALITY_CHECK:
                issues.append(
                    self._issue(
                        step.step_id,
                        "excluded_field_used",
                        f"Field {field} is excluded from analysis.",
                        field=field,
                        suggestion="Remove this field from analysis steps or use it only in a quality_check step.",
                    )
                )

        if step.limit is not None and step.limit <= 0:
            issues.append(
                self._issue(
                    step.step_id,
                    "invalid_limit",
                    "limit must be a positive integer.",
                    suggestion="Set limit to a positive integer such as 10.",
                )
            )
        if step.sort_order is not None and step.sort_order not in {"asc", "desc"}:
            issues.append(
                self._issue(
                    step.step_id,
                    "invalid_sort_order",
                    "sort_order must be 'asc' or 'desc'.",
                    suggestion="Use sort_order='desc' for top/highest and sort_order='asc' for bottom/lowest.",
                )
            )

        if step.tool_name:
            tool = get_tool_by_name(step.tool_name)
            if tool is None:
                issues.append(
                    self._issue(
                        step.step_id,
                        "unknown_tool",
                        f"Unknown tool_name: {step.tool_name}.",
                        suggestion="Select a tool_name exactly from Available tools.",
                    )
                )
            elif tool.operation != step.operation:
                issues.append(
                    self._issue(
                        step.step_id,
                        "tool_operation_mismatch",
                        f"Tool {step.tool_name} requires operation {tool.operation.value}, got {step.operation.value}.",
                        suggestion=f"Set operation to '{tool.operation.value}' for tool_name '{step.tool_name}'.",
                    )
                )

        if step.operation == PlanOperation.QUALITY_CHECK:
            if not all_step_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_fields",
                        "quality_check requires fields.",
                        suggestion="Put the fields used by later steps into input_fields.",
                    )
                )
            return issues

        if step.operation == PlanOperation.DESCRIPTIVE_STATS:
            if not step.metric_fields and not step.dimension_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_fields",
                        "descriptive_stats requires fields.",
                        suggestion="Choose at least one numeric metric or groupable/display field.",
                    )
                )
            return issues

        if step.operation == PlanOperation.CORRELATION:
            if len(step.metric_fields) < 2:
                issues.append(
                    self._issue(
                        step.step_id,
                        "insufficient_metrics",
                        "correlation requires at least two metric fields.",
                        suggestion="Select two fields with can_correlate=true.",
                    )
                )
            for field in step.metric_fields:
                if field in capabilities and not capabilities[field].can_correlate:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be used for correlation.",
                            field=field,
                            suggestion="Replace it with a numeric field where can_correlate=true.",
                        )
                    )
            return issues

        if step.operation == PlanOperation.GROUP_COMPARE:
            self._require_metric_dimension(
                issues,
                step,
                metric_message="group_compare requires at least one metric.",
                dimension_message="group_compare requires at least one dimension.",
            )
            for field in step.metric_fields:
                if field in capabilities and not capabilities[field].can_aggregate:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be aggregated.",
                            field=field,
                            suggestion="Move this field to dimension_fields or choose another can_aggregate metric.",
                        )
                    )
            for field in step.dimension_fields:
                if field in capabilities and not capabilities[field].can_group_by:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be grouped by.",
                            field=field,
                            suggestion="Use this as a label/filter or choose another can_group_by field.",
                        )
                    )
            return issues

        if step.operation == PlanOperation.TIME_SERIES:
            if not step.metric_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_metric",
                        "time_series requires at least one metric.",
                        suggestion="Select a field where can_aggregate=true.",
                    )
                )
            if not step.time_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_time_field",
                        "time_series requires at least one time field.",
                        suggestion="Select a field where can_time_series=true.",
                    )
                )
            for field in step.metric_fields:
                if field in capabilities and not capabilities[field].can_aggregate:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be aggregated.",
                            field=field,
                            suggestion="Replace it with a can_aggregate metric.",
                        )
                    )
            for field in step.dimension_fields:
                if field in capabilities and not capabilities[field].can_group_by:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be used as a time-series group.",
                            field=field,
                            suggestion="Use a groupable label field or omit dimension_fields for a single line.",
                        )
                    )
            for field in step.time_fields:
                if field in capabilities and not capabilities[field].can_time_series:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be used for time-series analysis.",
                            field=field,
                            suggestion="Choose a field with can_time_series=true.",
                        )
                    )
            return issues

        if step.operation == PlanOperation.RANKING:
            if not step.metric_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_metric",
                        "ranking requires at least one metric.",
                        suggestion="Select one can_rank numeric field.",
                    )
                )
            for field in step.metric_fields:
                if field in capabilities and not capabilities[field].can_rank:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be ranked.",
                            field=field,
                            suggestion="Replace it with a field where can_rank=true.",
                        )
                    )
            return issues

        if step.operation in {PlanOperation.DISTRIBUTION, PlanOperation.OUTLIER_SENSITIVITY}:
            if not step.metric_fields:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_metric",
                        f"{step.operation.value} requires at least one metric.",
                        suggestion="Select one numeric metric field.",
                    )
                )
            return issues

        if step.operation == PlanOperation.CHART:
            self._validate_chart_step(issues, step, capabilities)
            return issues

        if step.operation == PlanOperation.FILTER:
            if not step.filters:
                issues.append(
                    self._issue(
                        step.step_id,
                        "missing_filters",
                        "filter_records requires at least one filter.",
                        suggestion="Add a filter condition such as title contains entity_name.",
                    )
                )
            return issues

        if step.operation == PlanOperation.AGGREGATION:
            self._require_metric_dimension(
                issues,
                step,
                metric_message="aggregation_table requires at least one metric.",
                dimension_message="aggregation_table requires at least one dimension.",
            )
            for field in step.metric_fields:
                if field in capabilities and not capabilities[field].can_aggregate:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be aggregated.",
                            field=field,
                            suggestion="Choose a can_aggregate numeric field.",
                        )
                    )
            for field in step.dimension_fields:
                if field in capabilities and not capabilities[field].can_group_by:
                    issues.append(
                        self._issue(
                            step.step_id,
                            "unsupported_operation",
                            f"{field} cannot be grouped by.",
                            field=field,
                            suggestion="Choose a can_group_by field.",
                        )
                    )
            return issues

        return issues

    def _validate_chart_step(
        self,
        issues: list[PlanValidationIssue],
        step,
        capabilities: dict[str, ColumnCapabilities],
    ) -> None:
        if not step.metric_fields:
            issues.append(
                self._issue(
                    step.step_id,
                    "missing_metric",
                    "chart requires at least one metric.",
                    suggestion="Select one metric field that can be aggregated or charted.",
                )
            )
        if step.tool_name == "topn_bar_chart" and not step.dimension_fields:
            issues.append(
                self._issue(
                    step.step_id,
                    "missing_dimension",
                    "topn_bar_chart requires a label or dimension field.",
                    suggestion="Use a can_be_label or can_group_by field as dimension_fields.",
                )
            )
        if step.chart_type not in {"bar", "line", "table", "histogram", None}:
            issues.append(
                self._issue(
                    step.step_id,
                    "unsupported_chart_type",
                    f"Unsupported chart type: {step.chart_type}.",
                    suggestion="Use chart_type='bar', 'line', 'histogram', or omit it.",
                )
            )
        if step.tool_name == "topn_bar_chart" and step.chart_type not in {"bar", None}:
            issues.append(
                self._issue(
                    step.step_id,
                    "unsupported_chart_type",
                    "topn_bar_chart must use chart_type='bar'.",
                    suggestion="Set chart_type='bar'.",
                )
            )
        if step.tool_name == "histogram_chart" and step.chart_type not in {"histogram", None}:
            issues.append(
                self._issue(
                    step.step_id,
                    "unsupported_chart_type",
                    "histogram_chart must use chart_type='histogram'.",
                    suggestion="Set chart_type='histogram'.",
                )
            )
        for field in step.metric_fields:
            if field in capabilities and not capabilities[field].can_aggregate:
                issues.append(
                    self._issue(
                        step.step_id,
                        "unsupported_operation",
                        f"{field} cannot be charted as a metric.",
                        field=field,
                        suggestion="Choose a numeric metric with can_aggregate=true.",
                    )
                )
        for field in step.dimension_fields:
            if field in capabilities and not capabilities[field].can_group_by:
                issues.append(
                    self._issue(
                        step.step_id,
                        "unsupported_operation",
                        f"{field} cannot be charted as a grouping dimension.",
                        field=field,
                        suggestion="Choose a can_group_by field or move it to filters/label usage if supported.",
                    )
                )

    def _require_metric_dimension(
        self,
        issues: list[PlanValidationIssue],
        step,
        *,
        metric_message: str,
        dimension_message: str,
    ) -> None:
        if not step.metric_fields:
            issues.append(
                self._issue(
                    step.step_id,
                    "missing_metric",
                    metric_message,
                    suggestion="Select a field where can_aggregate=true.",
                )
            )
        if not step.dimension_fields:
            issues.append(
                self._issue(
                    step.step_id,
                    "missing_dimension",
                    dimension_message,
                    suggestion="Select a field where can_group_by=true.",
                )
            )

    def _all_step_fields(self, step) -> list[str]:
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

    def _has_quality_check(self, draft_plan: DraftAnalysisPlan) -> bool:
        return any(step.operation == PlanOperation.QUALITY_CHECK for step in draft_plan.steps)

    def _issue(
        self,
        step_id: str | None,
        issue_type: str,
        message: str,
        field: str | None = None,
        suggestion: str | None = None,
    ) -> PlanValidationIssue:
        return PlanValidationIssue(
            issue_type=issue_type,
            message=message,
            step_id=step_id,
            field=field,
            repair_suggestion=suggestion,
        )
