"""Dispatch validated analysis plan steps to deterministic pandas tools."""

from __future__ import annotations

import pandas as pd

from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.dataset_intelligence.utils import to_jsonable
from graph_data_analysis.schemas.execution import StepExecutionResult, StepExecutionStatus
from graph_data_analysis.schemas.planning import AnalysisPlanStep, PlanOperation
from graph_data_analysis.tools.charts import histogram_chart, topn_bar_chart
from graph_data_analysis.tools.correlation import correlation_analysis
from graph_data_analysis.tools.filtering import apply_filters, filter_records
from graph_data_analysis.tools.grouping import aggregation_table, group_compare
from graph_data_analysis.tools.ranking import ranking
from graph_data_analysis.tools.registry import get_tool_by_name
from graph_data_analysis.tools.schemas import ToolExecutionOutput
from graph_data_analysis.tools.statistics import (
    descriptive_stats,
    distribution_summary,
    outlier_sensitivity,
    quality_check,
)
from graph_data_analysis.tools.time_series import time_series


class StepOperationExecutor:
    """Execute one validated analysis plan step against a DataFrame."""

    def __init__(self, config: AnalysisExecutorConfig | None = None) -> None:
        self.config = config or AnalysisExecutorConfig()

    def execute(self, dataframe: pd.DataFrame, step: AnalysisPlanStep) -> StepExecutionResult:
        missing_fields = [field for field in self._step_fields(step) if field not in dataframe.columns]
        if missing_fields:
            return self._failed(
                step,
                errors=[f"Missing fields in loaded dataset: {', '.join(missing_fields)}"],
            )

        filtered = apply_filters(dataframe, step.filters)
        if filtered.empty:
            return self._failed(
                step,
                row_count=int(dataframe.shape[0]),
                errors=["No rows matched the selected filters."],
            )

        try:
            tool_output = self._run_tool(filtered, step)
        except Exception as exc:  # pragma: no cover - defensive boundary
            return self._failed(step, row_count=int(filtered.shape[0]), errors=[f"{type(exc).__name__}: {exc}"])

        if not tool_output.result:
            return self._failed(
                step,
                row_count=int(filtered.shape[0]),
                warnings=tool_output.warnings,
                errors=["Tool returned an empty result."],
            )
        return self._success(
            step,
            row_count=int(filtered.shape[0]),
            valid_row_count=tool_output.valid_row_count,
            result=tool_output.result,
            warnings=tool_output.warnings,
        )

    def _run_tool(self, dataframe: pd.DataFrame, step: AnalysisPlanStep) -> ToolExecutionOutput:
        tool_name = step.tool_name or ""
        operation = self._operation_for_step(step)
        if tool_name == "filter_records" or operation == PlanOperation.FILTER:
            return filter_records(dataframe, step)
        if tool_name == "aggregation_table" or operation == PlanOperation.AGGREGATION:
            return aggregation_table(dataframe, step, self.config)
        if operation == PlanOperation.QUALITY_CHECK:
            return quality_check(dataframe, step)
        if operation == PlanOperation.DESCRIPTIVE_STATS:
            return descriptive_stats(dataframe, step, self.config)
        if operation == PlanOperation.CORRELATION:
            return correlation_analysis(dataframe, step, self.config)
        if operation == PlanOperation.GROUP_COMPARE:
            return group_compare(dataframe, step, self.config)
        if operation == PlanOperation.TIME_SERIES:
            return time_series(dataframe, step, self.config)
        if operation == PlanOperation.RANKING:
            return ranking(dataframe, step, self.config)
        if operation == PlanOperation.DISTRIBUTION:
            return distribution_summary(dataframe, step, self.config)
        if operation == PlanOperation.OUTLIER_SENSITIVITY:
            return outlier_sensitivity(dataframe, step)
        if operation == PlanOperation.CHART:
            if tool_name == "histogram_chart" or step.chart_type == "histogram":
                return histogram_chart(dataframe, step, self.config)
            return topn_bar_chart(dataframe, step)
        raise ValueError(f"Unsupported operation: {step.operation.value}")

    def _operation_for_step(self, step: AnalysisPlanStep) -> PlanOperation:
        tool = get_tool_by_name(step.tool_name)
        return tool.operation if tool else step.operation

    def _step_fields(self, step: AnalysisPlanStep) -> list[str]:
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

    def _success(
        self,
        step: AnalysisPlanStep,
        *,
        row_count: int,
        valid_row_count: int,
        result: dict,
        warnings: list[str] | None = None,
    ) -> StepExecutionResult:
        return StepExecutionResult(
            step_id=step.step_id,
            tool_name=step.tool_name,
            operation=step.operation,
            status=StepExecutionStatus.SUCCESS,
            input_fields=self._step_fields(step),
            row_count=row_count,
            valid_row_count=valid_row_count,
            result=to_jsonable(result),
            warnings=warnings or [],
        )

    def _failed(
        self,
        step: AnalysisPlanStep,
        *,
        row_count: int = 0,
        warnings: list[str] | None = None,
        errors: list[str] | None = None,
    ) -> StepExecutionResult:
        return StepExecutionResult(
            step_id=step.step_id,
            tool_name=step.tool_name,
            operation=step.operation,
            status=StepExecutionStatus.FAILED,
            input_fields=self._step_fields(step),
            row_count=row_count,
            valid_row_count=0,
            result={},
            warnings=warnings or [],
            errors=errors or [],
        )
