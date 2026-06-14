"""LangGraph state contracts."""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from graph_data_analysis.schemas.common import RouteDecision
from graph_data_analysis.schemas.dataset import (
    AnalysisConstraints,
    CapabilityMatrix,
    ColumnSemanticHint,
    ContextPack,
    DatasetIntelligenceOutput,
    DatasetProfile,
    EvidenceItem,
    IngestionReport,
    QualityReport,
    SemanticColumn,
    SourceInfo,
)
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlan, AnalysisPlannerOutput
from graph_data_analysis.schemas.reporting import ReportWriterOutput
from graph_data_analysis.schemas.workflow import DataAnalysisWorkflowOutput


class AnalysisState(TypedDict, total=False):
    """Shared state for the future LangGraph workflow.

    List fields use additive reducers so independent graph nodes can append
    findings without overwriting earlier results.
    """

    dataset_path: str
    sheet_name: str | None
    user_question: str | None
    execution_feedback: str | None
    replan_attempts: int
    dataset_id: str
    dataset_intelligence_output: DatasetIntelligenceOutput
    source_info: SourceInfo
    ingestion_report: IngestionReport
    dataset_profile: DatasetProfile
    semantic_schema: list[SemanticColumn]
    semantic_hints: list[ColumnSemanticHint]
    quality_report: QualityReport
    capability_matrix: CapabilityMatrix
    analysis_constraints: AnalysisConstraints
    context_pack: ContextPack
    analysis_plan: AnalysisPlan
    planner_output: AnalysisPlannerOutput
    execution_output: AnalysisExecutionOutput
    report_output: ReportWriterOutput
    workflow_output: DataAnalysisWorkflowOutput
    evidence_ledger: Annotated[list[EvidenceItem], add]
    route_decision: RouteDecision
    errors: Annotated[list[str], add]
    warnings: Annotated[list[str], add]
