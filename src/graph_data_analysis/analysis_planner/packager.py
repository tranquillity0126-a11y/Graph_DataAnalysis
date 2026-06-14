"""Final AnalysisPlan packaging."""

from __future__ import annotations

from graph_data_analysis.schemas.planning import (
    AnalysisPlan,
    DraftAnalysisPlan,
    PlannerStatus,
    PlanValidationResult,
)


class PlanPackager:
    """Convert a valid draft plan into the stable executor contract."""

    def package(
        self,
        draft_plan: DraftAnalysisPlan,
        validation_result: PlanValidationResult,
        *,
        plan_id: str,
        status: PlannerStatus,
    ) -> AnalysisPlan:
        return AnalysisPlan(
            plan_id=plan_id,
            analysis_goal=draft_plan.analysis_goal,
            analysis_type=draft_plan.analysis_type,
            selected_fields=self._selected_fields(draft_plan),
            steps=draft_plan.steps,
            quality_notes=draft_plan.quality_notes,
            assumptions=draft_plan.assumptions,
            fallback_strategy=draft_plan.fallback_strategy,
            validation=validation_result,
            status=status,
            created_by=draft_plan.created_by,
        )

    def _selected_fields(self, draft_plan: DraftAnalysisPlan) -> dict[str, list[str]]:
        metrics: list[str] = []
        dimensions: list[str] = []
        time_fields: list[str] = []
        for step in draft_plan.steps:
            metrics.extend(step.metric_fields)
            dimensions.extend(step.dimension_fields)
            time_fields.extend(step.time_fields)
        return {
            "metrics": list(dict.fromkeys(metrics)),
            "dimensions": list(dict.fromkeys(dimensions)),
            "time_fields": list(dict.fromkeys(time_fields)),
        }
