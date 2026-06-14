"""Report Writer Agent entry point."""

from __future__ import annotations

from graph_data_analysis.report_writer.findings import FindingBuilder
from graph_data_analysis.report_writer.graph import build_report_writer_graph
from graph_data_analysis.report_writer.providers import (
    HeuristicReportDraftProvider,
    PromptedReportDraftProvider,
    ReportDraftProvider,
)
from graph_data_analysis.report_writer.types import ReportWriterConfig
from graph_data_analysis.report_writer.validator import ClaimValidator
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlan
from graph_data_analysis.schemas.reporting import ReportStatus, ReportWriterOutput


class ReportWriterAgent:
    """Create a validated report from execution results and evidence."""

    def __init__(
        self,
        *,
        config: ReportWriterConfig | None = None,
        finding_builder: FindingBuilder | None = None,
        draft_provider: ReportDraftProvider | None = None,
        claim_validator: ClaimValidator | None = None,
        prefer_langgraph: bool = True,
    ) -> None:
        self.config = config or ReportWriterConfig()
        self.finding_builder = finding_builder or FindingBuilder()
        self.draft_provider = draft_provider or HeuristicReportDraftProvider(self.config)
        self.claim_validator = claim_validator or ClaimValidator(self.config)
        self.prefer_langgraph = prefer_langgraph

    @classmethod
    def from_llm(
        cls,
        llm,
        *,
        config: ReportWriterConfig | None = None,
    ) -> "ReportWriterAgent":
        """Create a report writer backed by an injected chat model."""

        from llm.prompts import load_prompt_template

        resolved_config = config or ReportWriterConfig()
        return cls(
            config=resolved_config,
            draft_provider=PromptedReportDraftProvider(
                llm,
                load_prompt_template("evidence_report_generation.md"),
                resolved_config,
            ),
        )

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | None = None,
        config: ReportWriterConfig | None = None,
    ) -> "ReportWriterAgent":
        """Create a report writer from the shared root-level LLM configuration."""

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
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
    ) -> ReportWriterOutput:
        if self.prefer_langgraph:
            try:
                graph = build_report_writer_graph(
                    config=self.config,
                    finding_builder=self.finding_builder,
                    draft_provider=self.draft_provider,
                    claim_validator=self.claim_validator,
                )
                result = graph.invoke(
                    {
                        "user_question": user_question,
                        "dataset_intelligence": dataset_intelligence,
                        "analysis_plan": analysis_plan,
                        "execution_output": execution_output,
                        "evidence_ledger": evidence_ledger,
                        "attempts": 0,
                        "errors": [],
                        "warnings": [],
                    }
                )
                return result["report_output"]
            except ImportError:
                pass
        return self._run_sequential(
            user_question=user_question,
            dataset_intelligence=dataset_intelligence,
            analysis_plan=analysis_plan,
            execution_output=execution_output,
            evidence_ledger=evidence_ledger,
        )

    def _run_sequential(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
    ) -> ReportWriterOutput:
        findings = self.finding_builder.build(
            execution_output=execution_output,
            evidence_ledger=evidence_ledger,
        )
        report = None
        validation_result = None
        errors: list[str] = []
        warnings: list[str] = []
        for attempt in range(1, self.config.max_report_attempts + 1):
            try:
                report = self.draft_provider.draft(
                    user_question=user_question,
                    dataset_intelligence=dataset_intelligence,
                    analysis_plan=analysis_plan,
                    execution_output=execution_output,
                    evidence_ledger=evidence_ledger,
                    findings=findings,
                    validation_errors=validation_result.issues if validation_result else [],
                    attempt=attempt,
                )
            except Exception as exc:
                warnings.append(f"LLM 报告撰写失败，已使用规则兜底。{type(exc).__name__}: {exc}")
                report = HeuristicReportDraftProvider(self.config).draft(
                    user_question=user_question,
                    dataset_intelligence=dataset_intelligence,
                    analysis_plan=analysis_plan,
                    execution_output=execution_output,
                    evidence_ledger=evidence_ledger,
                    findings=findings,
                    validation_errors=validation_result.issues if validation_result else [],
                    attempt=attempt,
                )
            validation_result = self.claim_validator.validate(
                report,
                findings=findings,
                evidence_ledger=evidence_ledger,
                attempt=attempt,
            )
            if validation_result.is_valid:
                return ReportWriterOutput(
                    report=report,
                    findings=findings,
                    validation_result=validation_result,
                    attempts=attempt,
                    status=ReportStatus.VALIDATED,
                    warnings=warnings,
                )

        if validation_result is not None:
            errors.extend(issue.message for issue in validation_result.issues)
        return ReportWriterOutput(
            report=report,
            findings=findings,
            validation_result=validation_result,
            attempts=self.config.max_report_attempts,
            status=ReportStatus.FAILED,
            errors=errors,
            warnings=warnings,
        )
