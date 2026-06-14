"""Evidence ledger construction for dataset intelligence outputs."""

from __future__ import annotations

from graph_data_analysis.schemas.common import EvidenceType
from graph_data_analysis.schemas.dataset import (
    CapabilityMatrix,
    DatasetProfile,
    EvidenceItem,
    QualityReport,
    SemanticColumn,
)


class EvidenceWriter:
    """Convert deterministic dataset facts into traceable evidence items."""

    CREATED_BY = "dataset_intelligence_agent"

    def write_initial_evidence(
        self,
        *,
        dataset_id: str,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
        quality_report: QualityReport,
        capability_matrix: CapabilityMatrix,
    ) -> list[EvidenceItem]:
        evidence: list[EvidenceItem] = [
            self._profile_evidence(dataset_id, dataset_profile),
            self._schema_evidence(dataset_id, semantic_schema),
            self._capability_evidence(dataset_id, capability_matrix),
        ]
        evidence.extend(self._quality_evidence(dataset_id, quality_report))
        return evidence

    def _profile_evidence(self, dataset_id: str, profile: DatasetProfile) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=f"{dataset_id}_profile_001",
            evidence_type=EvidenceType.DATASET_PROFILE,
            calculation_method="pandas structural profiling",
            result={
                "row_count": profile.row_count,
                "column_count": profile.column_count,
                "duplicate_rate": profile.duplicate_rate,
                "memory_size_bytes": profile.memory_size_bytes,
            },
            summary=(
                f"数据集包含 {profile.row_count} 行、{profile.column_count} 列，"
                f"重复行比例为 {profile.duplicate_rate:.1%}。"
            ),
            created_by=self.CREATED_BY,
        )

    def _schema_evidence(self, dataset_id: str, semantic_schema: list[SemanticColumn]) -> EvidenceItem:
        roles = {}
        for column in semantic_schema:
            roles.setdefault(column.primary_role.value, []).append(column.name)
        return EvidenceItem(
            evidence_id=f"{dataset_id}_schema_001",
            evidence_type=EvidenceType.SEMANTIC_SCHEMA,
            calculation_method="basic rule role inference",
            result={"roles": roles},
            summary="第一智能体只用强规则识别 id、time、flag 等基础角色，其余任务级角色交给后续规划。",
            created_by=self.CREATED_BY,
        )

    def _capability_evidence(self, dataset_id: str, capability_matrix: CapabilityMatrix) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=f"{dataset_id}_capability_001",
            evidence_type=EvidenceType.CAPABILITY,
            calculation_method="physical profile and quality based capability derivation",
            result={
                "dataset_capabilities": capability_matrix.dataset_capabilities,
                "recommended_metrics": capability_matrix.recommended_metrics,
                "recommended_dimensions": capability_matrix.recommended_dimensions,
                "time_columns": capability_matrix.time_columns,
                "excluded_columns": capability_matrix.excluded_columns,
            },
            summary="字段能力由物理类型、基础角色和质量问题推导，用于约束后续计划。",
            created_by=self.CREATED_BY,
        )

    def _quality_evidence(self, dataset_id: str, quality_report: QualityReport) -> list[EvidenceItem]:
        items = [
            EvidenceItem(
                evidence_id=f"{dataset_id}_quality_summary_001",
                evidence_type=EvidenceType.QUALITY_ISSUE,
                calculation_method="rule-based data quality audit",
                result={
                    "overall_score": quality_report.overall_score,
                    "issue_count": len(quality_report.issues),
                    "severe_issue_count": quality_report.severe_issue_count,
                    "needs_cleaning": quality_report.needs_cleaning,
                },
                summary=(
                    f"质量分为 {quality_report.overall_score}/100，"
                    f"检测到 {len(quality_report.issues)} 个质量问题。"
                ),
                created_by=self.CREATED_BY,
            )
        ]
        for index, issue in enumerate(quality_report.issues[:20], start=1):
            items.append(
                EvidenceItem(
                    evidence_id=f"{dataset_id}_quality_{index:03d}",
                    evidence_type=EvidenceType.QUALITY_ISSUE,
                    source_columns=[issue.column] if issue.column else issue.affected_columns,
                    calculation_method=f"quality rule: {issue.issue_type}",
                    result={
                        "issue_id": issue.issue_id,
                        "issue_type": issue.issue_type,
                        "severity": issue.severity.value,
                        "metric_value": issue.metric_value,
                        "threshold": issue.threshold,
                    },
                    summary=issue.evidence,
                    created_by=self.CREATED_BY,
                )
            )
        return items
