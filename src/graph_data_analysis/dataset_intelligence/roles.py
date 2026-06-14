"""Rule-based semantic role inference for dataset columns."""

from __future__ import annotations

import re

from graph_data_analysis.dataset_intelligence.role_hints import (
    ColumnSemanticHintProvider,
    build_hint_context,
)
from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.schemas.common import ColumnRole, PhysicalType
from graph_data_analysis.schemas.dataset import ColumnProfile, ColumnSemanticHint, DatasetProfile, SemanticColumn


class RoleInferenceEngine:
    """Infer only high-confidence basic roles in the first agent."""

    ID_NAME_PATTERN = re.compile(r"(^|_)(id|uuid|key|code|no|number)(_|$)")
    TIME_NAME_PATTERN = re.compile(r"(date|time|year|month|day|timestamp|dt)")
    FLAG_NAME_PATTERN = re.compile(r"(^is_|^has_|flag|enabled|active|valid)")
    BASIC_ROLES = {ColumnRole.ID, ColumnRole.TIME, ColumnRole.FLAG, ColumnRole.UNKNOWN}

    def __init__(
        self,
        config: DatasetIntelligenceConfig | None = None,
        hint_provider: ColumnSemanticHintProvider | None = None,
    ) -> None:
        self.config = config or DatasetIntelligenceConfig()
        self.hint_provider = hint_provider

    def infer(self, dataset_profile: DatasetProfile) -> list[SemanticColumn]:
        semantic_schema, _ = self.infer_with_hints(dataset_profile)
        return semantic_schema

    def infer_with_hints(self, dataset_profile: DatasetProfile) -> tuple[list[SemanticColumn], list[ColumnSemanticHint]]:
        base_schema = [
            self._infer_column(column, dataset_profile.row_count)
            for column in dataset_profile.column_profiles
        ]
        hints = self._request_hints(dataset_profile, base_schema)
        if not hints:
            return base_schema, []
        hints_by_name = {hint.name: hint for hint in hints}
        merged_schema = [
            self._merge_hint(column, hints_by_name.get(column.name))
            for column in base_schema
        ]
        return merged_schema, hints

    def _infer_column(self, column: ColumnProfile, row_count: int) -> SemanticColumn:
        scores = {role: 0.0 for role in ColumnRole}
        reasons: list[str] = []
        name = column.name.lower()

        has_id_name = bool(self.ID_NAME_PATTERN.search(name))
        if has_id_name:
            scores[ColumnRole.ID] += 0.55
            reasons.append("字段名包含 id、编号、key 等强标识词")
        if has_id_name and column.unique_ratio >= self.config.unique_id_threshold and row_count >= 2:
            scores[ColumnRole.ID] += 0.35
            reasons.append("非空值几乎唯一，符合标识列特征")

        datetime_rate = float(column.parse_hints.get("datetime_parse_success_rate") or 0.0)
        datetime_like_non_numeric = (
            column.physical_type == PhysicalType.DATETIME
            or (
                column.physical_type not in {PhysicalType.INTEGER, PhysicalType.FLOAT}
                and datetime_rate >= self.config.datetime_parse_threshold
            )
        )
        if datetime_like_non_numeric:
            scores[ColumnRole.TIME] += 0.65
            reasons.append("字段值可稳定解析为日期或时间")
        if self.TIME_NAME_PATTERN.search(name):
            scores[ColumnRole.TIME] += 0.30
            reasons.append("字段名包含时间类词")
        if self._looks_like_year_column(column):
            scores[ColumnRole.TIME] += 0.35
            reasons.append("数值范围像年份")

        if column.physical_type == PhysicalType.BOOLEAN:
            scores[ColumnRole.FLAG] += 0.75
            reasons.append("字段是布尔类型")
        if self.FLAG_NAME_PATTERN.search(name):
            scores[ColumnRole.FLAG] += 0.30
            reasons.append("字段名包含标记类词")
        if column.unique_count <= 2 and column.physical_type in {PhysicalType.STRING, PhysicalType.CATEGORY}:
            scores[ColumnRole.FLAG] += 0.20
            reasons.append("字段只有两个以内的不同值，可能是标记字段")

        bounded_scores = {role: max(0.0, min(score, 1.0)) for role, score in scores.items()}
        primary_role = max(bounded_scores, key=bounded_scores.get)
        if bounded_scores[primary_role] < 0.20:
            primary_role = ColumnRole.UNKNOWN
            bounded_scores[ColumnRole.UNKNOWN] = 1.0

        secondary_roles = [
            role
            for role, score in sorted(bounded_scores.items(), key=lambda item: item[1], reverse=True)
            if role not in {primary_role, ColumnRole.UNKNOWN} and score >= 0.30
        ][:2]
        confidence = round(bounded_scores[primary_role], 4)
        reason = "；".join(dict.fromkeys(reasons)) or "第一智能体不做任务级语义角色判断，保留为 unknown"
        return SemanticColumn(
            name=column.name,
            primary_role=primary_role,
            secondary_roles=secondary_roles,
            confidence=confidence,
            decided_by="rules",
            reason=reason,
            role_scores={role: round(score, 4) for role, score in bounded_scores.items() if score > 0},
        )

    def _request_hints(
        self,
        dataset_profile: DatasetProfile,
        base_schema: list[SemanticColumn],
    ) -> list[ColumnSemanticHint]:
        if not self.config.enable_llm_role_hints or self.hint_provider is None:
            return []
        column_by_name = {column.name: column for column in dataset_profile.column_profiles}
        hint_contexts = []
        for semantic_column in base_schema:
            if not self._needs_semantic_hint(semantic_column):
                continue
            profile = column_by_name[semantic_column.name]
            hint_contexts.append(
                build_hint_context(
                    profile,
                    rule_role=semantic_column.primary_role,
                    rule_confidence=semantic_column.confidence,
                    rule_reason=semantic_column.reason,
                )
            )
        if not hint_contexts:
            return []
        dataset_summary = (
            f"{dataset_profile.row_count} rows, {dataset_profile.column_count} columns. "
            f"Columns: {', '.join(dataset_profile.columns[:20])}"
        )
        try:
            return self.hint_provider.infer_hints(
                hint_contexts[: self.config.max_llm_hint_columns],
                dataset_summary=dataset_summary,
            )
        except Exception:
            return []

    def _needs_semantic_hint(self, semantic_column: SemanticColumn) -> bool:
        if semantic_column.primary_role == ColumnRole.UNKNOWN:
            return True
        return semantic_column.confidence < self.config.llm_hint_confidence_threshold

    def _merge_hint(
        self,
        semantic_column: SemanticColumn,
        hint: ColumnSemanticHint | None,
    ) -> SemanticColumn:
        if hint is None:
            return semantic_column
        if hint.suggested_role not in self.BASIC_ROLES:
            return semantic_column
        hint_confidence = max(0.0, min(float(hint.confidence), 1.0))
        if hint_confidence <= 0:
            return semantic_column
        role_scores = dict(semantic_column.role_scores)
        role_scores[hint.suggested_role] = min(
            1.0,
            role_scores.get(hint.suggested_role, 0.0)
            + hint_confidence * self.config.llm_hint_weight,
        )
        primary_role = max(role_scores, key=role_scores.get)
        if role_scores[primary_role] < 0.20:
            primary_role = ColumnRole.UNKNOWN
            role_scores[ColumnRole.UNKNOWN] = 1.0
        secondary_roles = [
            role
            for role, score in sorted(role_scores.items(), key=lambda item: item[1], reverse=True)
            if role not in {primary_role, ColumnRole.UNKNOWN} and score >= 0.30
        ][:2]
        hint_reason = f"LLM semantic hint suggests {hint.suggested_role.value}: {hint.reason}"
        return semantic_column.model_copy(
            update={
                "primary_role": primary_role,
                "secondary_roles": secondary_roles,
                "confidence": round(role_scores[primary_role], 4),
                "decided_by": "rules+llm_hint",
                "reason": f"{semantic_column.reason}; {hint_reason}",
                "role_scores": {
                    role: round(score, 4)
                    for role, score in role_scores.items()
                    if score > 0
                },
            }
        )

    def _looks_like_year_column(self, column: ColumnProfile) -> bool:
        stats = column.numeric_stats
        if not stats or stats.minimum is None or stats.maximum is None:
            return False
        return 1800 <= stats.minimum <= 2200 and 1800 <= stats.maximum <= 2200 and column.name.endswith("year")
