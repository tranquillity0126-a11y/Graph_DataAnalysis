"""Fallback planning when LLM-generated plans fail validation."""

from __future__ import annotations

from graph_data_analysis.analysis_planner.providers import HeuristicPlanGenerationProvider
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput
from graph_data_analysis.schemas.planning import DraftAnalysisPlan, IntentFieldSelection


class FallbackPlanBuilder:
    """Build a conservative plan from validated dataset constraints."""

    def __init__(self) -> None:
        self.heuristic_generator = HeuristicPlanGenerationProvider()

    def build(
        self,
        intent_selection: IntentFieldSelection,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> DraftAnalysisPlan:
        draft = self.heuristic_generator.generate(
            intent_selection,
            dataset_intelligence,
            validation_errors=[],
            attempt=0,
        )
        return draft.model_copy(
            update={
                "assumptions": [
                    *draft.assumptions,
                    "前一个计划未通过校验，因此生成了保守兜底计划。",
                ],
                "fallback_strategy": "只使用当前字段能力矩阵确认可执行的保守分析步骤。",
            }
        )
