"""Schemas for the top-level data analysis workflow."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from graph_data_analysis.schemas.common import StrictBaseModel
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlannerOutput
from graph_data_analysis.schemas.reporting import ReportWriterOutput


class WorkflowStatus(str, Enum):
    """Top-level workflow status."""

    REPORTED = "reported"
    EXECUTED = "executed"
    EXECUTION_PARTIAL = "execution_partial"
    PLANNED = "planned"
    DATASET_FAILED = "dataset_failed"
    PLANNING_FAILED = "planning_failed"
    EXECUTION_FAILED = "execution_failed"
    REPORT_FAILED = "report_failed"


class DataAnalysisWorkflowOutput(StrictBaseModel):
    """Output of the current multi-agent workflow."""

    status: WorkflowStatus
    dataset_intelligence: DatasetIntelligenceOutput | None = None
    planner_output: AnalysisPlannerOutput | None = None
    executor_output: AnalysisExecutionOutput | None = None
    report_output: ReportWriterOutput | None = None
    evidence_ledger: list[EvidenceItem] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
