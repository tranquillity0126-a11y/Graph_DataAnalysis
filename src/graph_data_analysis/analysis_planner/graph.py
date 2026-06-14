"""LangGraph subgraph for the Analysis Planner Agent."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.analysis_planner.fallback import FallbackPlanBuilder
from graph_data_analysis.analysis_planner.normalizer import PlanNormalizer
from graph_data_analysis.analysis_planner.packager import PlanPackager
from graph_data_analysis.analysis_planner.providers import (
    HeuristicIntentSelectionProvider,
    HeuristicPlanGenerationProvider,
    IntentSelectionProvider,
    PlanGenerationProvider,
)
from graph_data_analysis.analysis_planner.types import AnalysisPlannerConfig, PlannerGraphState
from graph_data_analysis.analysis_planner.validator import PlanValidator
from graph_data_analysis.schemas.planning import AnalysisPlannerOutput, PlannerStatus


def build_analysis_planner_graph(
    *,
    config: AnalysisPlannerConfig | None = None,
    intent_provider: IntentSelectionProvider | None = None,
    plan_provider: PlanGenerationProvider | None = None,
):
    """Build the planner subgraph."""

    from langgraph.graph import END, StateGraph

    resolved_config = config or AnalysisPlannerConfig()
    resolved_intent_provider = intent_provider or HeuristicIntentSelectionProvider(resolved_config)
    resolved_plan_provider = plan_provider or HeuristicPlanGenerationProvider()
    validator = PlanValidator(resolved_config)
    fallback_builder = FallbackPlanBuilder()
    packager = PlanPackager()
    normalizer = PlanNormalizer()

    def select_intent(state: PlannerGraphState) -> dict[str, Any]:
        try:
            intent = resolved_intent_provider.select(
                state["user_question"],
                state["dataset_intelligence"],
            )
            return {"intent_selection": intent}
        except Exception as exc:
            intent = HeuristicIntentSelectionProvider(resolved_config).select(
                state["user_question"],
                state["dataset_intelligence"],
            )
            return {
                "intent_selection": intent,
                "warnings": [
                    *state.get("warnings", []),
                    f"LLM 意图理解失败，已使用规则兜底。{type(exc).__name__}: {exc}",
                ],
            }

    def generate_plan(state: PlannerGraphState) -> dict[str, Any]:
        attempt = int(state.get("attempts", 0)) + 1
        validation_errors = []
        if state.get("validation_result"):
            validation_errors = state["validation_result"].issues
        try:
            draft = resolved_plan_provider.generate(
                state["intent_selection"],
                state["dataset_intelligence"],
                validation_errors=validation_errors,
                attempt=attempt,
            )
            draft = normalizer.normalize(draft, state["intent_selection"])
            return {"draft_plan": draft, "attempts": attempt, "fallback_used": False}
        except Exception as exc:
            draft = HeuristicPlanGenerationProvider().generate(
                state["intent_selection"],
                state["dataset_intelligence"],
                validation_errors=validation_errors,
                attempt=attempt,
            )
            draft = normalizer.normalize(draft, state["intent_selection"])
            return {
                "draft_plan": draft,
                "attempts": attempt,
                "fallback_used": False,
                "warnings": [
                    *state.get("warnings", []),
                    f"LLM 分析计划生成失败，已使用规则兜底。{type(exc).__name__}: {exc}",
                ],
            }

    def validate_plan(state: PlannerGraphState) -> dict[str, Any]:
        result = validator.validate(
            state["draft_plan"],
            state["dataset_intelligence"],
            attempt=int(state.get("attempts", 0)),
        )
        return {
            "validation_result": result,
            "validation_errors": [issue.model_dump() for issue in result.issues],
        }

    def fallback_plan(state: PlannerGraphState) -> dict[str, Any]:
        draft = fallback_builder.build(
            state["intent_selection"],
            state["dataset_intelligence"],
        )
        result = validator.validate(
            draft,
            state["dataset_intelligence"],
            attempt=int(state.get("attempts", 0)),
        )
        return {
            "draft_plan": draft,
            "validation_result": result,
            "validation_errors": [issue.model_dump() for issue in result.issues],
            "fallback_used": True,
            "warnings": [
                *state.get("warnings", []),
                "计划器在多次校验后使用了兜底计划。",
            ],
        }

    def package_plan(state: PlannerGraphState) -> dict[str, Any]:
        validation_result = state["validation_result"]
        if state.get("fallback_used"):
            status = PlannerStatus.FALLBACK if validation_result.is_valid else PlannerStatus.FAILED
        else:
            status = PlannerStatus.VALID if validation_result.is_valid else PlannerStatus.FAILED
        plan = packager.package(
            state["draft_plan"],
            validation_result,
            plan_id=_plan_id(state),
            status=status,
        )
        output = AnalysisPlannerOutput(
            plan=plan,
            intent_selection=state.get("intent_selection"),
            draft_plan=state.get("draft_plan"),
            validation_result=validation_result,
            attempts=int(state.get("attempts", 0)),
            status=status,
            errors=[] if validation_result.is_valid else [issue.message for issue in validation_result.issues],
            warnings=state.get("warnings") or [],
        )
        return {"planner_output": output}

    def route_after_validation(state: PlannerGraphState) -> str:
        validation_result = state["validation_result"]
        if validation_result.is_valid:
            return "package_plan"
        if int(state.get("attempts", 0)) < resolved_config.max_plan_attempts:
            return "generate_plan"
        return "fallback_plan"

    graph = StateGraph(PlannerGraphState)
    graph.add_node("select_intent", select_intent)
    graph.add_node("generate_plan", generate_plan)
    graph.add_node("validate_plan", validate_plan)
    graph.add_node("fallback_plan", fallback_plan)
    graph.add_node("package_plan", package_plan)

    graph.set_entry_point("select_intent")
    graph.add_edge("select_intent", "generate_plan")
    graph.add_edge("generate_plan", "validate_plan")
    graph.add_conditional_edges(
        "validate_plan",
        route_after_validation,
        {
            "generate_plan": "generate_plan",
            "fallback_plan": "fallback_plan",
            "package_plan": "package_plan",
        },
    )
    graph.add_edge("fallback_plan", "package_plan")
    graph.add_edge("package_plan", END)
    return graph.compile()


def _plan_id(state: PlannerGraphState) -> str:
    dataset_id = state["dataset_intelligence"].dataset_id
    return f"plan_{dataset_id}_001"
