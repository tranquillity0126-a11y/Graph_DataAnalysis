"""Normalize LLM draft plans toward the user's tool-level intent."""

from __future__ import annotations

from graph_data_analysis.schemas.common import EvidenceType
from graph_data_analysis.schemas.planning import (
    AnalysisPlanStep,
    DraftAnalysisPlan,
    IntentFieldSelection,
    PlanOperation,
)


class PlanNormalizer:
    """Apply deterministic shape fixes after LLM generation, before validation."""

    def normalize(
        self,
        draft: DraftAnalysisPlan,
        intent: IntentFieldSelection,
    ) -> DraftAnalysisPlan:
        steps = [
            self._normalize_step(step, intent)
            for step in draft.steps
        ]
        return draft.model_copy(update={"steps": steps})

    def _normalize_step(
        self,
        step: AnalysisPlanStep,
        intent: IntentFieldSelection,
    ) -> AnalysisPlanStep:
        if self._should_be_topn_chart(step, intent):
            metric = (step.metric_fields or intent.primary_metrics or [None])[0]
            label = (
                step.dimension_fields
                or intent.label_fields
                or intent.dimensions
                or []
            )
            if metric and label:
                dimension = label[:1]
                input_fields = list(
                    dict.fromkeys(
                        [
                            *step.input_fields,
                            metric,
                            *dimension,
                            *(condition.field for condition in step.filters),
                        ]
                    )
                )
                parameters = {
                    **step.parameters,
                    "aggregation": step.parameters.get("aggregation", "sum"),
                    "chart_type": "bar",
                }
                return step.model_copy(
                    update={
                        "tool_name": "topn_bar_chart",
                        "operation": PlanOperation.CHART,
                        "input_fields": input_fields,
                        "metric_fields": [metric],
                        "dimension_fields": dimension,
                        "chart_type": "bar",
                        "limit": step.limit or intent.limit or 10,
                        "sort_order": step.sort_order or intent.sort_order or "desc",
                        "parameters": parameters,
                        "method": "topn_bar_chart",
                        "expected_output": step.expected_output or "Top-N bar chart data.",
                        "expected_evidence_type": EvidenceType.CHART,
                    }
                )
        return step

    def _should_be_topn_chart(
        self,
        step: AnalysisPlanStep,
        intent: IntentFieldSelection,
    ) -> bool:
        if intent.operation_hint != "topn_bar_chart" and intent.chart_type != "bar":
            return False
        if step.tool_name == "topn_bar_chart":
            return False
        if step.operation not in {PlanOperation.RANKING, PlanOperation.CHART}:
            return False
        return bool(intent.primary_metrics and (intent.label_fields or intent.dimensions or step.dimension_fields))
