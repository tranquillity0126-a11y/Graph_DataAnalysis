"""Internal types and config for the Report Writer Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlan
from graph_data_analysis.schemas.reporting import (
    EvidenceBackedReport,
    ReportFinding,
    ReportValidationResult,
    ReportWriterOutput,
)


@dataclass(slots=True)
class ReportWriterConfig:
    """Runtime knobs for report drafting and claim validation."""

    max_report_attempts: int = 1
    max_key_findings: int = 5
    max_evidence_references: int = 12
    allow_causal_language: bool = False


class ReportWriterGraphState(TypedDict, total=False):
    """State carried inside the Report Writer LangGraph subgraph."""

    user_question: str
    dataset_intelligence: DatasetIntelligenceOutput
    analysis_plan: AnalysisPlan
    execution_output: AnalysisExecutionOutput
    evidence_ledger: list[EvidenceItem]
    findings: list[ReportFinding]
    report: EvidenceBackedReport
    validation_result: ReportValidationResult
    report_output: ReportWriterOutput
    attempts: int
    errors: list[str]
    warnings: list[str]
    validation_errors: list[dict[str, Any]]
