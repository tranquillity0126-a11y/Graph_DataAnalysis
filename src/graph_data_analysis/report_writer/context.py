"""Context compression for report drafting providers."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.report_writer.types import ReportWriterConfig
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlan
from graph_data_analysis.schemas.reporting import ReportFinding, ReportValidationIssue


def build_report_context(
    *,
    user_question: str,
    dataset_intelligence: DatasetIntelligenceOutput,
    analysis_plan: AnalysisPlan,
    execution_output: AnalysisExecutionOutput,
    evidence_ledger: list[EvidenceItem],
    findings: list[ReportFinding],
    validation_errors: list[ReportValidationIssue] | None = None,
    config: ReportWriterConfig | None = None,
) -> dict[str, Any]:
    """Build a compact, LLM-safe report context."""

    resolved_config = config or ReportWriterConfig()
    context_pack = dataset_intelligence.context_pack
    used_evidence_ids: set[str] = set()
    for finding in findings:
        used_evidence_ids.update(finding.evidence_ids)
    compact_evidence = [
        {
            "evidence_id": evidence.evidence_id,
            "evidence_type": evidence.evidence_type.value,
            "summary": evidence.summary,
            "source_columns": evidence.source_columns,
            "calculation_method": evidence.calculation_method,
        }
        for evidence in evidence_ledger
        if evidence.evidence_id in used_evidence_ids
    ][: resolved_config.max_evidence_references]
    return {
        "user_question": user_question,
        "dataset_summary": context_pack.dataset_summary if context_pack else "",
        "analysis_goal": analysis_plan.analysis_goal,
        "analysis_type": analysis_plan.analysis_type.value,
        "execution_status": execution_output.status.value,
        "findings": [finding.model_dump(mode="json") for finding in findings],
        "evidence": compact_evidence,
        "quality_summary": (context_pack.quality_summary if context_pack else [])[:5],
        "validation_errors": [
            issue.model_dump(mode="json") for issue in (validation_errors or [])
        ],
    }
