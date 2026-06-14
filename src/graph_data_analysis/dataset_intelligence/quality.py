"""Rule-based data quality auditing."""

from __future__ import annotations

import re
from collections import defaultdict

from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.schemas.common import ColumnRole, QualitySeverity
from graph_data_analysis.schemas.dataset import ColumnProfile, DatasetProfile, QualityIssue, QualityReport, SemanticColumn


class QualityAuditor:
    """Detect common tabular data quality issues without using an LLM."""

    RATING_10_PATTERN = re.compile(r"(rating_10|score_10|score$|rating$)")
    RATING_100_PATTERN = re.compile(r"(rating_100|score_100)")
    PERCENT_PATTERN = re.compile(r"(percent|percentage|pct)")
    NON_NEGATIVE_PATTERN = re.compile(
        r"(amount|price|cost|budget|revenue|sales|quantity|count|views|members|rank|minutes|duration|episode)"
    )
    SENTINEL_VALUES = {-999999, -99999, -9999, -999, 999, 9999, 99999, 999999}

    def __init__(self, config: DatasetIntelligenceConfig | None = None) -> None:
        self.config = config or DatasetIntelligenceConfig()

    def audit(
        self,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
    ) -> QualityReport:
        issues: list[QualityIssue] = []
        roles_by_column = {column.name: column.primary_role for column in semantic_schema}

        if dataset_profile.row_count == 0:
            issues.append(
                self._issue(
                    "empty_dataset",
                    QualitySeverity.CRITICAL,
                    "数据集没有任何行。",
                    recommended_action="请提供非空数据集后再分析。",
                )
            )

        if dataset_profile.duplicate_rate > 0.10:
            issues.append(
                self._issue(
                    "high_duplicate_rows",
                    QualitySeverity.MEDIUM,
                    f"重复行比例为 {dataset_profile.duplicate_rate:.1%}。",
                    metric_value=dataset_profile.duplicate_rate,
                    threshold=0.10,
                    recommended_action="聚合分析前建议检查重复行。",
                )
            )

        for column in dataset_profile.column_profiles:
            issues.extend(self._audit_column(column, roles_by_column.get(column.name, ColumnRole.UNKNOWN)))

        severe_issue_count = sum(
            1 for issue in issues if issue.severity in {QualitySeverity.HIGH, QualitySeverity.CRITICAL}
        )
        score = self._score(issues)
        summary = self._summary(issues)
        needs_cleaning = severe_issue_count > 0 or self._medium_issue_count(issues) >= 4
        return QualityReport(
            overall_score=score,
            issues=[issue.model_copy(update={"issue_id": f"q_{index:03d}"}) for index, issue in enumerate(issues, start=1)],
            summary=summary,
            needs_cleaning=needs_cleaning,
            severe_issue_count=severe_issue_count,
        )

    def _audit_column(self, column: ColumnProfile, role: ColumnRole) -> list[QualityIssue]:
        issues: list[QualityIssue] = []
        if column.missing_rate >= self.config.high_missing_threshold:
            issues.append(
                self._issue(
                    "high_missing_rate",
                    QualitySeverity.HIGH,
                    f"{column.name} 缺失率为 {column.missing_rate:.1%}。",
                    column=column.name,
                    metric_value=column.missing_rate,
                    threshold=self.config.high_missing_threshold,
                    recommended_action="清洗前避免将该字段作为主要分析变量。",
                )
            )
        elif column.missing_rate >= self.config.medium_missing_threshold:
            issues.append(
                self._issue(
                    "medium_missing_rate",
                    QualitySeverity.MEDIUM,
                    f"{column.name} 缺失率为 {column.missing_rate:.1%}。",
                    column=column.name,
                    metric_value=column.missing_rate,
                    threshold=self.config.medium_missing_threshold,
                    recommended_action="谨慎使用，并在报告中说明缺失情况。",
                )
            )

        if column.unique_count <= 1 and column.missing_rate < 1.0:
            issues.append(
                self._issue(
                    "constant_column",
                    QualitySeverity.LOW,
                    f"{column.name} 只有一个非空唯一值。",
                    column=column.name,
                    metric_value=column.unique_count,
                    threshold=1,
                    recommended_action="建议从对比分析中排除。",
                )
            )

        if column.numeric_stats:
            stats = column.numeric_stats
            if stats.outlier_rate >= self.config.severe_outlier_rate_threshold:
                severity = QualitySeverity.HIGH
            elif stats.outlier_rate >= self.config.outlier_rate_threshold:
                severity = QualitySeverity.MEDIUM
            else:
                severity = None
            if severity:
                issues.append(
                    self._issue(
                        "high_outlier_rate",
                        severity,
                        f"{column.name} 异常值率为 {stats.outlier_rate:.1%}。",
                        column=column.name,
                        metric_value=stats.outlier_rate,
                        threshold=self.config.outlier_rate_threshold,
                        recommended_action="考虑使用稳健统计，或在解释前查看异常值。",
                    )
                )
            issues.extend(self._range_issues(column))
            issues.extend(self._sentinel_issues(column))

        if column.datetime_stats:
            parse_rate = column.datetime_stats.parse_success_rate
            if 0 < parse_rate < self.config.datetime_parse_threshold:
                issues.append(
                    self._issue(
                        "datetime_parse_failures",
                        QualitySeverity.MEDIUM,
                        f"{column.name} 日期解析成功率为 {parse_rate:.1%}。",
                        column=column.name,
                        metric_value=parse_rate,
                        threshold=self.config.datetime_parse_threshold,
                        recommended_action="时间序列分析前建议统一日期格式。",
                    )
                )

        if role == ColumnRole.ID and column.missing_rate > 0:
            issues.append(
                self._issue(
                    "missing_identifier_values",
                    QualitySeverity.MEDIUM,
                    f"类似 ID 的字段 {column.name} 存在缺失值。",
                    column=column.name,
                    metric_value=column.missing_rate,
                    threshold=0,
                    recommended_action="去重或关联前请检查行标识。",
                )
            )

        return issues

    def _range_issues(self, column: ColumnProfile) -> list[QualityIssue]:
        stats = column.numeric_stats
        if not stats or stats.minimum is None or stats.maximum is None:
            return []
        name = column.name.lower()
        issues: list[QualityIssue] = []
        if self.RATING_100_PATTERN.search(name) and (stats.minimum < 0 or stats.maximum > 100):
            issues.append(self._range_issue(column, 0, 100))
        elif self.RATING_10_PATTERN.search(name) and (stats.minimum < 0 or stats.maximum > 10):
            issues.append(self._range_issue(column, 0, 10))
        elif self.PERCENT_PATTERN.search(name) and (stats.minimum < 0 or stats.maximum > 100):
            issues.append(self._range_issue(column, 0, 100))
        if self.NON_NEGATIVE_PATTERN.search(name) and stats.negative_count > 0:
            issues.append(
                self._issue(
                    "unexpected_negative_values",
                    QualitySeverity.MEDIUM,
                    f"{column.name} 包含 {stats.negative_count} 个负值。",
                    column=column.name,
                    metric_value=stats.negative_count,
                    threshold=0,
                    recommended_action="确认该指标是否允许负值。",
                )
            )
        return issues

    def _range_issue(self, column: ColumnProfile, minimum: int, maximum: int) -> QualityIssue:
        stats = column.numeric_stats
        assert stats is not None
        return self._issue(
            "possible_range_violation",
            QualitySeverity.MEDIUM,
            f"{column.name} 预期范围像是 {minimum}-{maximum}，实际观测范围为 {stats.minimum}-{stats.maximum}。",
            column=column.name,
            metric_value=f"{stats.minimum}-{stats.maximum}",
            threshold=f"{minimum}-{maximum}",
            recommended_action="报告前请确认评分或百分比量纲。",
        )

    def _sentinel_issues(self, column: ColumnProfile) -> list[QualityIssue]:
        if not column.top_values:
            return []
        values = {item.value for item in column.top_values if isinstance(item.value, (int, float))}
        sentinels = sorted(value for value in values if value in self.SENTINEL_VALUES)
        if not sentinels:
            return []
        return [
            self._issue(
                "suspicious_sentinel_value",
                QualitySeverity.MEDIUM,
                f"{column.name} 包含疑似哨兵值：{sentinels}。",
                column=column.name,
                metric_value=", ".join(str(value) for value in sentinels),
                recommended_action="可将疑似哨兵值视作缺失，或先确认其业务含义。",
            )
        ]

    def _issue(
        self,
        issue_type: str,
        severity: QualitySeverity,
        evidence: str,
        *,
        column: str | None = None,
        metric_value: float | str | int | None = None,
        threshold: float | str | int | None = None,
        recommended_action: str | None = None,
    ) -> QualityIssue:
        return QualityIssue(
            issue_id="pending",
            issue_type=issue_type,
            severity=severity,
            column=column,
            evidence=evidence,
            metric_value=metric_value,
            threshold=threshold,
            recommended_action=recommended_action,
        )

    def _score(self, issues: list[QualityIssue]) -> int:
        weights = {
            QualitySeverity.INFO: 0,
            QualitySeverity.LOW: 1,
            QualitySeverity.MEDIUM: 4,
            QualitySeverity.HIGH: 10,
            QualitySeverity.CRITICAL: 25,
        }
        penalty = sum(weights[issue.severity] for issue in issues)
        return max(0, 100 - penalty)

    def _summary(self, issues: list[QualityIssue]) -> list[str]:
        if not issues:
            return ["规则检查未发现明显数据质量问题。"]
        counts: dict[str, int] = defaultdict(int)
        for issue in issues:
            counts[issue.issue_type] += 1
        return [f"{issue_type}: {count}" for issue_type, count in sorted(counts.items())]

    def _medium_issue_count(self, issues: list[QualityIssue]) -> int:
        return sum(1 for issue in issues if issue.severity == QualitySeverity.MEDIUM)
