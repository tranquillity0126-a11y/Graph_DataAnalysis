"""Evidence ledger writing for executed analysis steps."""

from __future__ import annotations

import re

from graph_data_analysis.schemas.dataset import EvidenceItem
from graph_data_analysis.schemas.execution import StepExecutionResult
from graph_data_analysis.schemas.planning import AnalysisPlan, AnalysisPlanStep


class ExecutionEvidenceWriter:
    """Convert validated step results into evidence items."""

    CREATED_BY = "analysis_executor_agent"

    def write(
        self,
        *,
        plan: AnalysisPlan,
        step: AnalysisPlanStep,
        step_result: StepExecutionResult,
    ) -> EvidenceItem:
        evidence_id = self._evidence_id(plan.plan_id, step.step_id)
        return EvidenceItem(
            evidence_id=evidence_id,
            evidence_type=step.expected_evidence_type,
            source_columns=step_result.input_fields,
            calculation_method=f"{step.tool_name or step.operation.value}:{step.method}",
            result=step_result.result,
            summary=self._summary(step, step_result),
            created_by=self.CREATED_BY,
            metadata={
                "plan_id": plan.plan_id,
                "step_id": step.step_id,
                "tool_name": step.tool_name,
                "operation": step.operation.value,
                "purpose": step.purpose,
                "row_count": step_result.row_count,
                "valid_row_count": step_result.valid_row_count,
            },
        )

    def _evidence_id(self, plan_id: str, step_id: str) -> str:
        raw = f"ev_exec_{plan_id}_{step_id}"
        return re.sub(r"[^a-zA-Z0-9_]+", "_", raw)

    def _summary(self, step: AnalysisPlanStep, step_result: StepExecutionResult) -> str:
        tool = step.tool_name or step.operation.value
        return (
            f"已执行 {step.step_id} 的 {tool} 工具，"
            f"使用 {step_result.valid_row_count} 条有效记录。"
        )
