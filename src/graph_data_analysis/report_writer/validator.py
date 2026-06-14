"""Deterministic validation for evidence-backed reports."""

from __future__ import annotations

from graph_data_analysis.report_writer.types import ReportWriterConfig
from graph_data_analysis.schemas.dataset import EvidenceItem
from graph_data_analysis.schemas.reporting import (
    EvidenceBackedReport,
    ReportFinding,
    ReportValidationIssue,
    ReportValidationResult,
)


class ClaimValidator:
    """Validate that report claims are grounded in the evidence ledger."""

    CAUSAL_TERMS = (
        "cause",
        "causes",
        "caused",
        "causal",
        "drives",
        "driven by",
        "leads to",
        "because of",
        "results in",
    )

    def __init__(self, config: ReportWriterConfig | None = None) -> None:
        self.config = config or ReportWriterConfig()

    def validate(
        self,
        report: EvidenceBackedReport,
        *,
        findings: list[ReportFinding],
        evidence_ledger: list[EvidenceItem],
        attempt: int,
    ) -> ReportValidationResult:
        issues: list[ReportValidationIssue] = []
        evidence_ids = {item.evidence_id for item in evidence_ledger}
        finding_ids = {finding.finding_id for finding in findings}
        evidence_table_ids = {item.evidence_id for item in report.evidence_table}

        if not report.title.strip():
            issues.append(self._issue("missing_title", "Report title is required."))
        if not report.executive_summary.strip():
            issues.append(self._issue("missing_summary", "Executive summary is required."))
        if not report.key_findings:
            issues.append(self._issue("missing_key_findings", "Report must include at least one key finding."))

        for claim in report.key_findings:
            if not claim.text.strip():
                issues.append(self._issue("empty_claim", "Claim text is empty.", claim_id=claim.claim_id))
            if not claim.evidence_ids:
                issues.append(self._issue("claim_missing_evidence", "Claim has no evidence references.", claim_id=claim.claim_id))
            for evidence_id in claim.evidence_ids:
                if evidence_id not in evidence_ids:
                    issues.append(
                        self._issue(
                            "unknown_evidence",
                            f"Claim references unknown evidence id {evidence_id}.",
                            claim_id=claim.claim_id,
                            evidence_id=evidence_id,
                        )
                    )
                if evidence_table_ids and evidence_id not in evidence_table_ids:
                    issues.append(
                        self._issue(
                            "evidence_not_in_table",
                            f"Claim evidence id {evidence_id} is not included in the report evidence table.",
                            claim_id=claim.claim_id,
                            evidence_id=evidence_id,
                        )
                    )
            for finding_id in claim.finding_ids:
                if finding_id not in finding_ids:
                    issues.append(
                        self._issue(
                            "unknown_finding",
                            f"Claim references unknown finding id {finding_id}.",
                            claim_id=claim.claim_id,
                        )
                    )
            if not self.config.allow_causal_language and self._has_causal_language(claim.text):
                issues.append(
                    self._issue(
                        "unsupported_causal_language",
                        "Claim uses causal language that is not supported by the current evidence contract.",
                        claim_id=claim.claim_id,
                    )
                )

        for section in report.sections:
            for claim_id in section.claim_ids:
                if claim_id not in {claim.claim_id for claim in report.key_findings}:
                    issues.append(
                        self._issue(
                            "section_unknown_claim",
                            f"Section references unknown claim id {claim_id}.",
                            claim_id=claim_id,
                        )
                    )
            for evidence_id in section.evidence_ids:
                if evidence_id not in evidence_ids:
                    issues.append(
                        self._issue(
                            "section_unknown_evidence",
                            f"Section references unknown evidence id {evidence_id}.",
                            evidence_id=evidence_id,
                        )
                    )

        return ReportValidationResult(
            is_valid=not issues,
            issues=issues,
            attempt=attempt,
        )

    def _has_causal_language(self, text: str) -> bool:
        lowered = text.lower()
        return any(term in lowered for term in self.CAUSAL_TERMS)

    def _issue(
        self,
        issue_type: str,
        message: str,
        *,
        claim_id: str | None = None,
        evidence_id: str | None = None,
    ) -> ReportValidationIssue:
        return ReportValidationIssue(
            issue_type=issue_type,
            message=message,
            claim_id=claim_id,
            evidence_id=evidence_id,
        )
