"""LangGraph subgraph for the Report Writer Agent."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.report_writer.findings import FindingBuilder
from graph_data_analysis.report_writer.providers import HeuristicReportDraftProvider, ReportDraftProvider
from graph_data_analysis.report_writer.types import ReportWriterConfig, ReportWriterGraphState
from graph_data_analysis.report_writer.validator import ClaimValidator
from graph_data_analysis.schemas.reporting import ReportStatus, ReportWriterOutput


def build_report_writer_graph(
    *,
    config: ReportWriterConfig | None = None,
    finding_builder: FindingBuilder | None = None,
    draft_provider: ReportDraftProvider | None = None,
    claim_validator: ClaimValidator | None = None,
):
    """Build the report writer subgraph."""

    from langgraph.graph import END, StateGraph

    resolved_config = config or ReportWriterConfig()
    resolved_finding_builder = finding_builder or FindingBuilder()
    resolved_draft_provider = draft_provider or HeuristicReportDraftProvider(resolved_config)
    resolved_claim_validator = claim_validator or ClaimValidator(resolved_config)

    def derive_findings(state: ReportWriterGraphState) -> dict[str, Any]:
        findings = resolved_finding_builder.build(
            execution_output=state["execution_output"],
            evidence_ledger=state["evidence_ledger"],
        )
        return {"findings": findings}

    def draft_report(state: ReportWriterGraphState) -> dict[str, Any]:
        attempt = int(state.get("attempts", 0)) + 1
        validation_errors = []
        if state.get("validation_result"):
            validation_errors = state["validation_result"].issues
        try:
            report = resolved_draft_provider.draft(
                user_question=state["user_question"],
                dataset_intelligence=state["dataset_intelligence"],
                analysis_plan=state["analysis_plan"],
                execution_output=state["execution_output"],
                evidence_ledger=state["evidence_ledger"],
                findings=state["findings"],
                validation_errors=validation_errors,
                attempt=attempt,
            )
            return {"report": report, "attempts": attempt}
        except Exception as exc:
            report = HeuristicReportDraftProvider(resolved_config).draft(
                user_question=state["user_question"],
                dataset_intelligence=state["dataset_intelligence"],
                analysis_plan=state["analysis_plan"],
                execution_output=state["execution_output"],
                evidence_ledger=state["evidence_ledger"],
                findings=state["findings"],
                validation_errors=validation_errors,
                attempt=attempt,
            )
            return {
                "report": report,
                "attempts": attempt,
                "warnings": [
                    *state.get("warnings", []),
                    f"LLM 报告撰写失败，已使用规则兜底。{type(exc).__name__}: {exc}",
                ],
            }

    def validate_report(state: ReportWriterGraphState) -> dict[str, Any]:
        result = resolved_claim_validator.validate(
            state["report"],
            findings=state["findings"],
            evidence_ledger=state["evidence_ledger"],
            attempt=int(state.get("attempts", 0)),
        )
        return {
            "validation_result": result,
            "validation_errors": [issue.model_dump() for issue in result.issues],
        }

    def package_report(state: ReportWriterGraphState) -> dict[str, Any]:
        validation_result = state.get("validation_result")
        status = (
            ReportStatus.VALIDATED
            if validation_result and validation_result.is_valid
            else ReportStatus.FAILED
        )
        output = ReportWriterOutput(
            report=state.get("report"),
            findings=state.get("findings") or [],
            validation_result=validation_result,
            attempts=int(state.get("attempts", 0)),
            status=status,
            errors=[] if status == ReportStatus.VALIDATED else [
                issue.message for issue in (validation_result.issues if validation_result else [])
            ],
            warnings=state.get("warnings") or [],
        )
        return {"report_output": output}

    def route_after_validation(state: ReportWriterGraphState) -> str:
        validation_result = state["validation_result"]
        if validation_result.is_valid:
            return "package_report"
        if int(state.get("attempts", 0)) < resolved_config.max_report_attempts:
            return "draft_report"
        return "package_report"

    graph = StateGraph(ReportWriterGraphState)
    graph.add_node("derive_findings", derive_findings)
    graph.add_node("draft_report", draft_report)
    graph.add_node("validate_report", validate_report)
    graph.add_node("package_report", package_report)

    graph.set_entry_point("derive_findings")
    graph.add_edge("derive_findings", "draft_report")
    graph.add_edge("draft_report", "validate_report")
    graph.add_conditional_edges(
        "validate_report",
        route_after_validation,
        {
            "draft_report": "draft_report",
            "package_report": "package_report",
        },
    )
    graph.add_edge("package_report", END)
    return graph.compile()
