"""Execution failure diagnosis for planner repair loops."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput
from graph_data_analysis.schemas.execution import (
    AnalysisExecutionOutput,
    ExecutionFailureCategory,
    ExecutionFailureDiagnosis,
    ExecutionFailureReport,
    StepValidationIssue,
)
from graph_data_analysis.schemas.planning import AnalysisPlan


class ExecutionFailureDiagnoser(Protocol):
    """Diagnose execution failures without modifying the plan directly."""

    def diagnose(
        self,
        *,
        execution_output: AnalysisExecutionOutput,
        analysis_plan: AnalysisPlan,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> ExecutionFailureReport:
        """Return a structured failure report for planner repair."""


class RuleBasedExecutionFailureDiagnoser:
    """Classify common execution failures deterministically."""

    def diagnose(
        self,
        *,
        execution_output: AnalysisExecutionOutput,
        analysis_plan: AnalysisPlan,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> ExecutionFailureReport:
        del dataset_intelligence
        failed_step = self._failed_step(execution_output)
        validation_issues = failed_step.validation.issues if failed_step and failed_step.validation else []
        messages = [
            *execution_output.errors,
            *(failed_step.errors if failed_step else []),
            *(issue.message for issue in validation_issues),
        ]
        diagnosis = self._diagnosis(messages, validation_issues)
        return ExecutionFailureReport(
            execution_id=execution_output.execution_id,
            plan_id=analysis_plan.plan_id,
            failed_step_id=failed_step.step_id if failed_step else None,
            failed_tool_name=failed_step.tool_name if failed_step else None,
            failed_operation=failed_step.operation.value if failed_step else None,
            errors=list(dict.fromkeys(messages)),
            warnings=execution_output.warnings,
            validation_issues=validation_issues,
            diagnosis=diagnosis,
        )

    def _failed_step(self, execution_output: AnalysisExecutionOutput):
        for step_result in execution_output.step_results:
            if step_result.validation and not step_result.validation.is_valid:
                return step_result
            if step_result.errors:
                return step_result
        return execution_output.step_results[-1] if execution_output.step_results else None

    def _diagnosis(
        self,
        messages: list[str],
        validation_issues: list[StepValidationIssue],
    ) -> ExecutionFailureDiagnosis:
        text = " ".join(messages).lower()
        issue_types = {issue.issue_type for issue in validation_issues}
        if "missing fields" in text or "does not exist" in text:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.FIELD_NOT_FOUND,
                reason="执行计划引用了数据集中不存在的字段。",
                repair_hint="回到 Planner，从 column_context 中重新选择真实存在的字段。",
                retryable=True,
            )
        if "unsupported" in text or "unknown tool" in text:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.UNSUPPORTED_TOOL,
                reason="计划使用了不支持的工具、图表类型或操作组合。",
                repair_hint="重新选择工具注册表中的 tool_name，并让 operation 与工具定义一致。",
                retryable=True,
            )
        if "no rows matched" in text or "missing_filtered_rows" in issue_types:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.SEMANTIC_MISMATCH,
                reason="筛选条件没有匹配到任何记录，可能是实体名称或筛选字段选错。",
                repair_hint="让 Planner 重新检查样本值、top_values 和用户提到的实体名称，必要时放宽或更换筛选条件。",
                retryable=True,
            )
        if "sample" in text or "insufficient" in text:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.INSUFFICIENT_SAMPLE,
                reason="有效样本量不足，无法可靠执行该统计工具。",
                repair_hint="换用描述统计、分布摘要，或选择缺失更少的指标字段。",
                retryable=True,
            )
        if "empty" in text or "missing_chart_rows" in issue_types or "empty_result" in issue_types:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.EMPTY_RESULT,
                reason="工具执行后没有产生可用结构化结果。",
                repair_hint="重新选择字段或工具；如果是图表，确认 metric、dimension/time 字段组合可产生数据。",
                retryable=True,
            )
        if "failed to load" in text:
            return ExecutionFailureDiagnosis(
                category=ExecutionFailureCategory.DATA_LOADING,
                reason="执行阶段重新读取数据失败。",
                repair_hint="检查 dataset_ref.source_path、文件权限和 Excel sheet_name。",
                retryable=False,
            )
        return ExecutionFailureDiagnosis(
            category=ExecutionFailureCategory.UNKNOWN,
            reason="执行失败，但未匹配到明确的规则类型。",
            repair_hint="把错误、失败 step 和字段材料返回 Planner，让 LLM 重新生成更保守的计划。",
            retryable=True,
        )


class PromptedExecutionFailureDiagnoser:
    """LLM-backed failure diagnoser that only explains repair direction."""

    def __init__(self, llm: Any, prompt_template: str) -> None:
        self.llm = llm
        self.prompt_template = prompt_template
        self.rule_based = RuleBasedExecutionFailureDiagnoser()

    def diagnose(
        self,
        *,
        execution_output: AnalysisExecutionOutput,
        analysis_plan: AnalysisPlan,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> ExecutionFailureReport:
        baseline = self.rule_based.diagnose(
            execution_output=execution_output,
            analysis_plan=analysis_plan,
            dataset_intelligence=dataset_intelligence,
        )
        prompt = self.prompt_template.format(
            failure_report_json=baseline.model_dump_json(),
            plan_json=analysis_plan.model_dump_json(),
            column_context_json=json.dumps(
                [column.model_dump(mode="json") for column in dataset_intelligence.column_context],
                ensure_ascii=False,
            ),
        )
        try:
            content = self._invoke(prompt)
            payload = self._extract_json_object(content)
            category = self._category(payload.get("category"), baseline.diagnosis.category)
            diagnosis = baseline.diagnosis.model_copy(
                update={
                    "category": category,
                    "reason": payload.get("reason", baseline.diagnosis.reason),
                    "repair_hint": payload.get("repair_hint", baseline.diagnosis.repair_hint),
                    "retryable": bool(payload.get("retryable", baseline.diagnosis.retryable)),
                    "suggested_fields": payload.get("suggested_fields", baseline.diagnosis.suggested_fields) or [],
                    "suggested_filters": payload.get("suggested_filters", baseline.diagnosis.suggested_filters) or [],
                }
            )
            return baseline.model_copy(update={"diagnosis": diagnosis})
        except Exception:
            return baseline

    def _category(self, raw_value: Any, fallback: ExecutionFailureCategory) -> ExecutionFailureCategory:
        try:
            return ExecutionFailureCategory(str(raw_value))
        except Exception:
            return fallback

    def _invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    def _extract_json_object(self, content: str) -> dict[str, Any]:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("LLM did not return a JSON object.")
        return payload
