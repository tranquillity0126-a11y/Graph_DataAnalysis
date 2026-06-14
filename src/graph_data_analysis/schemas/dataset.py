"""Schemas produced by the Dataset Intelligence Agent."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from graph_data_analysis.schemas.common import (
    ColumnRole,
    EvidenceType,
    FileType,
    PhysicalType,
    QualitySeverity,
    RouteDecision,
    StrictBaseModel,
)


class SourceInfo(StrictBaseModel):
    """Where the dataset came from and how it should be read."""

    dataset_id: str
    file_name: str
    file_path: str
    file_type: FileType | None = None
    sheet_name: str | None = None
    file_size_bytes: int | None = None
    file_hash: str | None = None


class DatasetRef(StrictBaseModel):
    """Lightweight data reference passed between agents instead of a DataFrame."""

    dataset_id: str
    source_path: str
    file_hash: str | None = None
    storage_type: str = "local_file"
    cache_key: str | None = None
    row_count: int = 0
    column_count: int = 0
    column_index: dict[str, int] = Field(default_factory=dict)


class IngestionReport(StrictBaseModel):
    """Result of converting a CSV or Excel source into a DataFrame."""

    success: bool
    row_count: int = 0
    column_count: int = 0
    original_columns: list[str] = Field(default_factory=list)
    normalized_columns: list[str] = Field(default_factory=list)
    encoding: str | None = None
    delimiter: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class ValueCount(StrictBaseModel):
    """A frequent value and its count."""

    value: Any
    count: int
    ratio: float


class NumericStats(StrictBaseModel):
    """Numeric distribution summary for one column."""

    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q1: float | None = None
    q3: float | None = None
    zero_count: int = 0
    negative_count: int = 0
    outlier_count: int = 0
    outlier_rate: float = 0.0


class DatetimeStats(StrictBaseModel):
    """Datetime parsing and range summary for one column."""

    parse_success_rate: float = 0.0
    minimum: str | None = None
    maximum: str | None = None
    time_span_days: int | None = None


class TextStats(StrictBaseModel):
    """Text length and content summary for one column."""

    average_length: float | None = None
    maximum_length: int | None = None
    empty_string_rate: float = 0.0
    delimiter_hints: list[str] = Field(default_factory=list)


class ColumnProfile(StrictBaseModel):
    """Deterministic structural profile of a single column."""

    name: str
    original_name: str
    physical_type: PhysicalType
    pandas_dtype: str
    missing_count: int
    missing_rate: float
    unique_count: int
    unique_ratio: float
    sample_values: list[Any] = Field(default_factory=list)
    top_values: list[ValueCount] = Field(default_factory=list)
    numeric_stats: NumericStats | None = None
    datetime_stats: DatetimeStats | None = None
    text_stats: TextStats | None = None
    parse_hints: dict[str, Any] = Field(default_factory=dict)


class DatasetProfile(StrictBaseModel):
    """Table-level and column-level structural profile."""

    row_count: int
    column_count: int
    columns: list[str]
    duplicate_row_count: int = 0
    duplicate_rate: float = 0.0
    memory_size_bytes: int | None = None
    column_profiles: list[ColumnProfile] = Field(default_factory=list)


class SemanticColumn(StrictBaseModel):
    """Inferred analysis role for one column."""

    name: str
    primary_role: ColumnRole
    secondary_roles: list[ColumnRole] = Field(default_factory=list)
    confidence: float
    decided_by: str
    reason: str
    role_scores: dict[ColumnRole, float] = Field(default_factory=dict)


class ColumnSemanticHint(StrictBaseModel):
    """Optional LLM-provided semantic hint for one column.

    The hint is merged into rule scores with a small configurable weight. It is
    never treated as ground truth by itself.
    """

    name: str
    suggested_role: ColumnRole
    confidence: float
    reason: str
    business_meaning: str | None = None
    alternative_roles: list[ColumnRole] = Field(default_factory=list)


class QualityIssue(StrictBaseModel):
    """One data quality finding."""

    issue_id: str
    issue_type: str
    severity: QualitySeverity
    column: str | None = None
    affected_columns: list[str] = Field(default_factory=list)
    evidence: str
    metric_value: float | str | int | None = None
    threshold: float | str | int | None = None
    recommended_action: str | None = None


class QualityReport(StrictBaseModel):
    """Aggregated data quality output."""

    overall_score: int
    issues: list[QualityIssue] = Field(default_factory=list)
    summary: list[str] = Field(default_factory=list)
    needs_cleaning: bool = False
    severe_issue_count: int = 0


class ColumnCapabilities(StrictBaseModel):
    """What downstream analysis operations are safe for one column."""

    column: str
    can_filter: bool = False
    can_group_by: bool = False
    can_aggregate: bool = False
    can_rank: bool = False
    can_correlate: bool = False
    can_time_series: bool = False
    can_be_label: bool = False
    can_search_entity: bool = False
    can_describe_text: bool = False
    can_plot_bar: bool = False
    can_plot_line: bool = False
    can_plot_scatter: bool = False
    can_plot_histogram: bool = False
    confidence: float = 0.5
    risk_notes: list[str] = Field(default_factory=list)
    should_exclude: bool = False
    requires_cleaning: bool = False
    reasons: list[str] = Field(default_factory=list)
    blocked_by_quality_issues: list[str] = Field(default_factory=list)


class CapabilityMatrix(StrictBaseModel):
    """Column capabilities plus dataset-level analysis affordances."""

    columns: dict[str, ColumnCapabilities] = Field(default_factory=dict)
    dataset_capabilities: dict[str, bool] = Field(default_factory=dict)
    recommended_metrics: list[str] = Field(default_factory=list)
    recommended_dimensions: list[str] = Field(default_factory=list)
    time_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)


class AnalysisConstraints(StrictBaseModel):
    """Rules that downstream agents must respect."""

    allowed_metrics: list[str] = Field(default_factory=list)
    allowed_dimensions: list[str] = Field(default_factory=list)
    allowed_time_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    required_cleaning_steps: list[str] = Field(default_factory=list)


class ContextPack(StrictBaseModel):
    """Compact, LLM-safe dataset context."""

    dataset_summary: str
    column_context: list[dict[str, Any]] = Field(default_factory=list)
    field_roles_summary: list[str] = Field(default_factory=list)
    quality_summary: list[str] = Field(default_factory=list)
    analysis_ready_fields: dict[str, list[str]] = Field(default_factory=dict)
    recommended_analysis_candidates: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ColumnContext(StrictBaseModel):
    """LLM-facing evidence packet for one column."""

    name: str
    original_name: str
    physical_type: PhysicalType
    pandas_dtype: str
    missing_rate: float
    unique_count: int
    unique_ratio: float
    sample_values: list[Any] = Field(default_factory=list)
    top_values: list[ValueCount] = Field(default_factory=list)
    numeric_stats: NumericStats | None = None
    datetime_stats: DatetimeStats | None = None
    text_stats: TextStats | None = None
    quality_risks: list[str] = Field(default_factory=list)
    basic_role: ColumnRole = ColumnRole.UNKNOWN
    basic_hints: list[str] = Field(default_factory=list)
    capability_flags: list[str] = Field(default_factory=list)
    capability_reasons: list[str] = Field(default_factory=list)


class EvidenceItem(StrictBaseModel):
    """A traceable fact that later claims can cite."""

    evidence_id: str
    evidence_type: EvidenceType
    source_columns: list[str] = Field(default_factory=list)
    calculation_method: str
    result: dict[str, Any] = Field(default_factory=dict)
    summary: str
    created_by: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetIntelligenceOutput(StrictBaseModel):
    """Complete output contract for the Dataset Intelligence Agent."""

    dataset_id: str
    source_info: SourceInfo
    dataset_ref: DatasetRef | None = None
    ingestion_report: IngestionReport
    dataset_profile: DatasetProfile | None = None
    column_context: list[ColumnContext] = Field(default_factory=list)
    semantic_schema: list[SemanticColumn] = Field(default_factory=list)
    semantic_hints: list[ColumnSemanticHint] = Field(default_factory=list)
    quality_report: QualityReport | None = None
    capability_matrix: CapabilityMatrix | None = None
    analysis_constraints: AnalysisConstraints | None = None
    context_pack: ContextPack | None = None
    initial_evidence: list[EvidenceItem] = Field(default_factory=list)
    route_decision: RouteDecision = RouteDecision.CONTINUE
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
