"""Analysis Planner Agent entry point."""

from __future__ import annotations

from graph_data_analysis.analysis_planner.fallback import FallbackPlanBuilder
from graph_data_analysis.analysis_planner.graph import build_analysis_planner_graph
from graph_data_analysis.analysis_planner.normalizer import PlanNormalizer
from graph_data_analysis.analysis_planner.packager import PlanPackager
from graph_data_analysis.analysis_planner.providers import (
    HeuristicIntentSelectionProvider,
    HeuristicPlanGenerationProvider,
    IntentSelectionProvider,
    PlanGenerationProvider,
    PromptedIntentSelectionProvider,
    PromptedPlanGenerationProvider,
)
from graph_data_analysis.analysis_planner.types import AnalysisPlannerConfig
from graph_data_analysis.analysis_planner.validator import PlanValidator
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput
from graph_data_analysis.schemas.planning import AnalysisPlannerOutput, PlannerStatus


class AnalysisPlannerAgent:
    """Create a validated, tool-aware analysis plan from user intent."""

    def __init__(
        self,
        *,
        config: AnalysisPlannerConfig | None = None,
        intent_provider: IntentSelectionProvider | None = None,
        plan_provider: PlanGenerationProvider | None = None,
        prefer_langgraph: bool = True,
    ) -> None:
        self.config = config or AnalysisPlannerConfig()
        self.intent_provider = intent_provider or HeuristicIntentSelectionProvider(self.config)
        self.plan_provider = plan_provider or HeuristicPlanGenerationProvider()
        self.prefer_langgraph = prefer_langgraph

    @classmethod
    def from_llm(
        cls,
        llm,
        *,
        config: AnalysisPlannerConfig | None = None,
    ) -> "AnalysisPlannerAgent":
        """Create a planner backed by an injected chat model."""

        from llm.prompts import load_prompt_template

        return cls(
            config=config,
            intent_provider=PromptedIntentSelectionProvider(
                llm,
                load_prompt_template("intent_field_selection.md"),
            ),
            plan_provider=PromptedPlanGenerationProvider(
                llm,
                load_prompt_template("analysis_plan_generation.md"),
            ),
        )

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | None = None,
        config: AnalysisPlannerConfig | None = None,
    ) -> "AnalysisPlannerAgent":
        """Create a planner from the shared root-level LLM configuration."""

        from llm.config import load_llm_config
        from llm.factory import create_chat_model

        model = create_chat_model(load_llm_config(env_file))
        if model is None:
            return cls(config=config)
        return cls.from_llm(model, config=config)

    def run(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> AnalysisPlannerOutput:
        if self.prefer_langgraph:
            try:
                graph = build_analysis_planner_graph(
                    config=self.config,
                    intent_provider=self.intent_provider,
                    plan_provider=self.plan_provider,
                )
                result = graph.invoke(
                    {
                        "user_question": user_question,
                        "dataset_intelligence": dataset_intelligence,
                        "attempts": 0,
                        "errors": [],
                        "warnings": [],
                    }
                )
                return result["planner_output"]
            except ImportError:
                pass
        return self._run_sequential(
            user_question=user_question,
            dataset_intelligence=dataset_intelligence,
        )

    def _run_sequential(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> AnalysisPlannerOutput:
        validator = PlanValidator(self.config)
        fallback_builder = FallbackPlanBuilder()
        packager = PlanPackager()
        normalizer = PlanNormalizer()
        warnings: list[str] = []
        try:
            intent = self.intent_provider.select(user_question, dataset_intelligence)
        except Exception as exc:
            warnings.append(f"LLM 意图理解失败，已使用规则兜底。{type(exc).__name__}: {exc}")
            intent = HeuristicIntentSelectionProvider(self.config).select(user_question, dataset_intelligence)

        validation_result = None
        draft = None
        for attempt in range(1, self.config.max_plan_attempts + 1):
            try:
                draft = self.plan_provider.generate(
                    intent,
                    dataset_intelligence,
                    validation_errors=validation_result.issues if validation_result else [],
                    attempt=attempt,
                )
            except Exception as exc:
                warnings.append(f"LLM 分析计划生成失败，已使用规则兜底。{type(exc).__name__}: {exc}")
                draft = HeuristicPlanGenerationProvider().generate(
                    intent,
                    dataset_intelligence,
                    validation_errors=validation_result.issues if validation_result else [],
                    attempt=attempt,
                )
            draft = normalizer.normalize(draft, intent)
            validation_result = validator.validate(
                draft,
                dataset_intelligence,
                attempt=attempt,
            )
            if validation_result.is_valid:
                plan = packager.package(
                    draft,
                    validation_result,
                    plan_id=f"plan_{dataset_intelligence.dataset_id}_001",
                    status=PlannerStatus.VALID,
                )
                return AnalysisPlannerOutput(
                    plan=plan,
                    intent_selection=intent,
                    draft_plan=draft,
                    validation_result=validation_result,
                    attempts=attempt,
                    status=PlannerStatus.VALID,
                    warnings=warnings,
                )

        fallback = fallback_builder.build(intent, dataset_intelligence)
        validation_result = validator.validate(
            fallback,
            dataset_intelligence,
            attempt=self.config.max_plan_attempts,
        )
        status = PlannerStatus.FALLBACK if validation_result.is_valid else PlannerStatus.FAILED
        plan = packager.package(
            fallback,
            validation_result,
            plan_id=f"plan_{dataset_intelligence.dataset_id}_001",
            status=status,
        )
        return AnalysisPlannerOutput(
            plan=plan,
            intent_selection=intent,
            draft_plan=fallback,
            validation_result=validation_result,
            attempts=self.config.max_plan_attempts,
            status=status,
            errors=[] if validation_result.is_valid else [issue.message for issue in validation_result.issues],
            warnings=[*warnings, "计划器在多次校验后使用了兜底计划。"],
        )
