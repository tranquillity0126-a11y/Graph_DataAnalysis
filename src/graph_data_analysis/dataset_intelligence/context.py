"""Build compact context packs for downstream LLM agents."""

from __future__ import annotations

import pandas as pd

from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.dataset_intelligence.utils import clean_records
from graph_data_analysis.schemas.dataset import (
    AnalysisConstraints,
    CapabilityMatrix,
    ContextPack,
    DatasetProfile,
    QualityReport,
    SemanticColumn,
)


class ContextPackBuilder:
    """Create a compact, fact-only context package from profiling outputs."""

    def __init__(self, config: DatasetIntelligenceConfig | None = None) -> None:
        self.config = config or DatasetIntelligenceConfig()

    def build(
        self,
        dataframe: pd.DataFrame,
        *,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
        quality_report: QualityReport,
        capability_matrix: CapabilityMatrix,
        analysis_constraints: AnalysisConstraints,
        user_question: str | None = None,
    ) -> ContextPack:
        dataset_summary = self._dataset_summary(dataset_profile, quality_report)
        column_context = self._column_context(dataset_profile, quality_report, capability_matrix)
        field_roles_summary = [
            f"{column.name}: basic_role={column.primary_role.value} "
            f"(confidence={column.confidence:.2f}; {column.reason})"
            for column in semantic_schema
        ]
        quality_summary = quality_report.summary or [
            issue.evidence for issue in quality_report.issues[: self.config.max_context_columns]
        ]
        analysis_ready_fields = {
            "metrics": capability_matrix.recommended_metrics,
            "dimensions": capability_matrix.recommended_dimensions,
            "display_dimensions": self._display_dimensions(capability_matrix),
            "time_columns": capability_matrix.time_columns,
            "excluded_columns": capability_matrix.excluded_columns,
        }
        candidates = self._recommended_candidates(capability_matrix, user_question=user_question)
        sample_rows = self._sample_rows(dataframe, capability_matrix)
        return ContextPack(
            dataset_summary=dataset_summary,
            column_context=column_context,
            field_roles_summary=field_roles_summary,
            quality_summary=quality_summary,
            analysis_ready_fields=analysis_ready_fields,
            recommended_analysis_candidates=candidates,
            sample_rows=sample_rows,
            warnings=analysis_constraints.warnings[:10],
        )

    def _column_context(
        self,
        dataset_profile: DatasetProfile,
        quality_report: QualityReport,
        capability_matrix: CapabilityMatrix,
    ) -> list[dict]:
        quality_by_column: dict[str, list[str]] = {}
        for issue in quality_report.issues:
            if issue.column:
                quality_by_column.setdefault(issue.column, []).append(issue.evidence)
        rows: list[dict] = []
        for profile in dataset_profile.column_profiles[: self.config.max_context_columns]:
            caps = capability_matrix.columns.get(profile.name)
            capability_flags = []
            if caps:
                capability_flags = [
                    flag
                    for flag in [
                        "can_filter",
                        "can_group_by",
                        "can_aggregate",
                        "can_rank",
                        "can_correlate",
                        "can_time_series",
                        "can_be_label",
                        "can_search_entity",
                        "can_plot_bar",
                        "can_plot_line",
                        "can_plot_scatter",
                        "can_plot_histogram",
                    ]
                    if getattr(caps, flag, False)
                ]
            rows.append(
                {
                    "name": profile.name,
                    "original_name": profile.original_name,
                    "physical_type": profile.physical_type.value,
                    "pandas_dtype": profile.pandas_dtype,
                    "missing_rate": profile.missing_rate,
                    "unique_count": profile.unique_count,
                    "unique_ratio": profile.unique_ratio,
                    "sample_values": profile.sample_values,
                    "top_values": [
                        item.model_dump(mode="json") for item in profile.top_values[:3]
                    ],
                    "numeric_stats": profile.numeric_stats.model_dump(mode="json") if profile.numeric_stats else None,
                    "datetime_stats": profile.datetime_stats.model_dump(mode="json") if profile.datetime_stats else None,
                    "text_stats": profile.text_stats.model_dump(mode="json") if profile.text_stats else None,
                    "quality_risks": quality_by_column.get(profile.name, []),
                    "capability_flags": capability_flags,
                    "capability_reasons": caps.reasons[:3] if caps else [],
                }
            )
        return rows

    def _dataset_summary(self, dataset_profile: DatasetProfile, quality_report: QualityReport) -> str:
        return (
            f"数据集有 {dataset_profile.row_count} 行、{dataset_profile.column_count} 列。"
            f"重复行比例为 {dataset_profile.duplicate_rate:.1%}。"
            f"质量分为 {quality_report.overall_score}/100，检测到 {len(quality_report.issues)} 个质量问题。"
        )

    def _recommended_candidates(
        self,
        capability_matrix: CapabilityMatrix,
        *,
        user_question: str | None,
    ) -> list[str]:
        candidates: list[str] = []
        if user_question:
            candidates.append(f"用户问题优先：{user_question}")
        if capability_matrix.dataset_capabilities.get("can_time_series"):
            candidates.append("趋势分析：按时间字段聚合数值指标。")
        if capability_matrix.dataset_capabilities.get("can_compare_groups"):
            candidates.append("分组对比：按类别维度比较数值指标。")
        if capability_matrix.dataset_capabilities.get("can_correlate_metrics"):
            candidates.append("相关分析：衡量多个数值指标之间的关系。")
        if capability_matrix.dataset_capabilities.get("can_rank_records"):
            candidates.append("排名分析：按指标找出靠前或靠后的记录。")
        if capability_matrix.dataset_capabilities.get("has_quality_warnings"):
            candidates.append("质量复查：说明缺失、异常值、范围等风险。")
        return candidates

    def _sample_rows(self, dataframe: pd.DataFrame, capability_matrix: CapabilityMatrix) -> list[dict]:
        preferred_columns = [
            *capability_matrix.time_columns,
            *self._display_dimensions(capability_matrix),
            *capability_matrix.recommended_dimensions,
            *capability_matrix.recommended_metrics,
        ]
        deduped_columns = []
        for column in preferred_columns:
            if column in dataframe.columns and column not in deduped_columns:
                deduped_columns.append(column)
        if not deduped_columns:
            deduped_columns = list(dataframe.columns)
        selected_columns = deduped_columns[: self.config.max_context_columns]
        records = dataframe[selected_columns].head(self.config.sample_row_limit).to_dict(orient="records")
        return clean_records(records)

    def _display_dimensions(self, capability_matrix: CapabilityMatrix) -> list[str]:
        return [
            name
            for name, capabilities in capability_matrix.columns.items()
            if capabilities.can_be_label and not capabilities.should_exclude
        ]
