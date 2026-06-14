"""Build analysis capabilities and downstream constraints."""

from __future__ import annotations

from collections import defaultdict
import re

from graph_data_analysis.schemas.common import ColumnRole, QualitySeverity
from graph_data_analysis.schemas.dataset import (
    AnalysisConstraints,
    CapabilityMatrix,
    ColumnCapabilities,
    DatasetProfile,
    QualityReport,
    SemanticColumn,
)


class CapabilityBuilder:
    """Translate physical profiles and basic roles into broad analysis affordances."""

    def build(
        self,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
        quality_report: QualityReport,
    ) -> tuple[CapabilityMatrix, AnalysisConstraints]:
        quality_by_column = self._quality_by_column(quality_report)
        profile_by_column = {column.name: column for column in dataset_profile.column_profiles}
        capabilities: dict[str, ColumnCapabilities] = {}

        for semantic_column in semantic_schema:
            profile = profile_by_column[semantic_column.name]
            issues = quality_by_column.get(semantic_column.name, [])
            capabilities[semantic_column.name] = self._build_column_capabilities(
                semantic_column,
                profile=profile,
                issues=issues,
                missing_rate=profile.missing_rate,
                quality_issue_ids=[issue.issue_id for issue in issues],
                has_high_severity_issue=any(
                    issue.severity in {QualitySeverity.HIGH, QualitySeverity.CRITICAL} for issue in issues
                ),
            )

        recommended_metrics = [
            name for name, caps in capabilities.items() if caps.can_aggregate and not caps.requires_cleaning
        ]
        recommended_dimensions = [
            name for name, caps in capabilities.items() if caps.can_group_by and not caps.requires_cleaning
        ]
        display_dimensions = [
            name
            for name, caps in capabilities.items()
            if caps.can_be_label and name not in recommended_dimensions and not caps.requires_cleaning
        ]
        time_columns = [name for name, caps in capabilities.items() if caps.can_time_series]
        excluded_columns = [name for name, caps in capabilities.items() if caps.should_exclude]
        dataset_capabilities = {
            "can_compare_groups": bool(recommended_metrics and recommended_dimensions),
            "can_time_series": bool(recommended_metrics and time_columns),
            "can_correlate_metrics": sum(1 for caps in capabilities.values() if caps.can_correlate) >= 2,
            "can_rank_records": bool(recommended_metrics),
            "can_make_charts": bool(recommended_metrics and (recommended_dimensions or display_dimensions or time_columns)),
            "has_quality_warnings": bool(quality_report.issues),
        }
        matrix = CapabilityMatrix(
            columns=capabilities,
            dataset_capabilities=dataset_capabilities,
            recommended_metrics=recommended_metrics,
            recommended_dimensions=recommended_dimensions,
            time_columns=time_columns,
            excluded_columns=excluded_columns,
        )
        constraints = AnalysisConstraints(
            allowed_metrics=[name for name, caps in capabilities.items() if caps.can_aggregate],
            allowed_dimensions=[*recommended_dimensions, *display_dimensions],
            allowed_time_columns=time_columns,
            excluded_columns=excluded_columns,
            warnings=[issue.evidence for issue in quality_report.issues[:8]],
            required_cleaning_steps=[
                issue.recommended_action
                for issue in quality_report.issues
                if issue.recommended_action and issue.severity in {QualitySeverity.HIGH, QualitySeverity.CRITICAL}
            ],
        )
        return matrix, constraints

    def _build_column_capabilities(
        self,
        semantic_column: SemanticColumn,
        *,
        profile,
        issues: list,
        missing_rate: float,
        quality_issue_ids: list[str],
        has_high_severity_issue: bool,
    ) -> ColumnCapabilities:
        role = semantic_column.primary_role
        physical_type = profile.physical_type.value
        caps = ColumnCapabilities(
            column=semantic_column.name,
            can_filter=True,
            requires_cleaning=has_high_severity_issue or missing_rate >= 0.30,
            blocked_by_quality_issues=quality_issue_ids,
            risk_notes=[issue.evidence for issue in issues],
        )

        if role == ColumnRole.ID:
            caps.should_exclude = True
            caps.can_filter = True
            caps.can_search_entity = True
            caps.confidence = 0.90
            caps.reasons.append("强标识列默认不参与聚合、相关和排行，但可用于筛选或精确定位记录。")
            return caps

        if role == ColumnRole.TIME:
            caps.can_group_by = True
            caps.can_time_series = True
            caps.can_plot_line = True
            caps.can_plot_bar = True
            caps.confidence = max(caps.confidence, 0.85)
            caps.reasons.append("时间字段可用于筛选、时间分组和趋势分析。")

        if role == ColumnRole.FLAG:
            caps.can_group_by = True
            caps.can_plot_bar = True
            caps.confidence = max(caps.confidence, 0.75)
            caps.reasons.append("标记字段可用于分组对比。")

        if physical_type in {"integer", "float"} and role != ColumnRole.TIME:
            caps.can_aggregate = True
            caps.can_rank = True
            caps.can_correlate = True
            caps.can_plot_histogram = True
            caps.can_plot_bar = True
            caps.can_plot_line = True
            caps.can_plot_scatter = True
            caps.confidence = max(caps.confidence, 0.80)
            caps.reasons.append("数值字段可作为候选指标，支持聚合、排行、相关、分布和图表。")

        if physical_type in {"string", "category", "boolean"}:
            caps.can_filter = True
            caps.can_search_entity = True
            caps.can_group_by = (
                profile.unique_ratio <= 0.80
                or profile.unique_count <= 100
                or self._is_display_text_dimension(semantic_column)
            )
            caps.can_plot_bar = caps.can_group_by
            caps.can_be_label = self._is_display_text_dimension(semantic_column) or profile.unique_ratio > 0.30
            caps.can_describe_text = physical_type == "string"
            caps.confidence = max(caps.confidence, 0.65)
            caps.reasons.append("文本或类别字段可作为筛选、候选分组或展示标签，最终用途由任务级规划决定。")

        if physical_type in {"integer", "float"} and profile.unique_ratio <= 0.30 and role != ColumnRole.TIME:
            caps.can_group_by = True
            caps.can_plot_bar = True
            caps.reasons.append("低基数数值字段也可作为候选分组字段。")

        if not caps.reasons:
            caps.reasons.append("保留为候选筛选字段，任务级角色交给 Planner 结合用户问题判断。")

        if caps.requires_cleaning:
            caps.reasons.append("字段存在质量风险，使用时需要在计划和报告中提示。")
        return caps

    def _is_display_text_dimension(self, semantic_column: SemanticColumn) -> bool:
        return bool(re.search(r"(^|_)(title|name|anime)(_|$)", semantic_column.name.lower()))

    def _quality_by_column(self, quality_report: QualityReport) -> dict[str, list]:
        quality_by_column: dict[str, list] = defaultdict(list)
        for issue in quality_report.issues:
            if issue.column:
                quality_by_column[issue.column].append(issue)
            for column in issue.affected_columns:
                quality_by_column[column].append(issue)
        return quality_by_column
