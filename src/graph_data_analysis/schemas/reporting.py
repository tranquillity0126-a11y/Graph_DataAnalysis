"""Schemas for the Evidence-backed Report Writer Agent."""

from __future__ import annotations

from enum import Enum

from pydantic import Field

from graph_data_analysis.schemas.common import StrictBaseModel


class FindingType(str, Enum):
    """High-level category for a derived report finding."""

    OVERVIEW = "overview"
    DATA_QUALITY = "data_quality"
    RELATIONSHIP = "relationship"
    GROUP_COMPARISON = "group_comparison"
    TIME_TREND = "time_trend"
    RANKING = "ranking"
    DISTRIBUTION = "distribution"
    OUTLIER_SENSITIVITY = "outlier_sensitivity"


class ReportStatus(str, Enum):
    """Final report writer status."""

    VALIDATED = "validated"
    FAILED = "failed"


class ReportFinding(StrictBaseModel):
    """A deterministic finding derived from execution evidence."""

    finding_id: str
    finding_type: FindingType
    title: str
    claim: str
    evidence_ids: list[str] = Field(default_factory=list)
    source_columns: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    confidence: str = "medium"
    limitations: list[str] = Field(default_factory=list)


class ReportClaim(StrictBaseModel):
    """A report claim that must be backed by evidence."""

    claim_id: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    finding_ids: list[str] = Field(default_factory=list)
    confidence: str = "medium"


class ReportSection(StrictBaseModel):
    """One section in the final report."""

    section_id: str
    title: str
    content: str
    claim_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class EvidenceReference(StrictBaseModel):
    """Compact reference to a ledger evidence item."""

    evidence_id: str
    evidence_type: str
    summary: str
    source_columns: list[str] = Field(default_factory=list)
    calculation_method: str


class EvidenceBackedReport(StrictBaseModel):
    """Final structured report that later export agents can render."""

    report_id: str
    title: str
    user_question: str
    executive_summary: str
    key_findings: list[ReportClaim] = Field(default_factory=list)
    sections: list[ReportSection] = Field(default_factory=list)
    evidence_table: list[EvidenceReference] = Field(default_factory=list)
    data_quality_notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    markdown: str
    created_by: str = "report_writer_agent"


class ReportValidationIssue(StrictBaseModel):
    """One deterministic issue found while validating a report."""

    issue_type: str
    message: str
    claim_id: str | None = None
    evidence_id: str | None = None


class ReportValidationResult(StrictBaseModel):
    """Result of validating a drafted report."""

    is_valid: bool
    issues: list[ReportValidationIssue] = Field(default_factory=list)
    attempt: int = 0


class ReportWriterOutput(StrictBaseModel):
    """Complete output of the Report Writer Agent."""

    report: EvidenceBackedReport | None = None
    findings: list[ReportFinding] = Field(default_factory=list)
    validation_result: ReportValidationResult | None = None
    attempts: int = 0
    status: ReportStatus = ReportStatus.FAILED
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
