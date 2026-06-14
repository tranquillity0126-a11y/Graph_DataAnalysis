"""Report drafting providers."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from graph_data_analysis.report_writer.context import build_report_context
from graph_data_analysis.report_writer.types import ReportWriterConfig
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput
from graph_data_analysis.schemas.planning import AnalysisPlan
from graph_data_analysis.schemas.reporting import (
    EvidenceBackedReport,
    EvidenceReference,
    ReportClaim,
    ReportFinding,
    ReportSection,
    ReportValidationIssue,
)


class ReportDraftProvider(Protocol):
    """Provider interface for report drafting."""

    def draft(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
        findings: list[ReportFinding],
        validation_errors: list[ReportValidationIssue] | None = None,
        attempt: int = 1,
    ) -> EvidenceBackedReport:
        """Return a structured report draft."""


class HeuristicReportDraftProvider:
    """Deterministic Chinese report drafting provider used by default and as fallback."""

    def __init__(self, config: ReportWriterConfig | None = None) -> None:
        self.config = config or ReportWriterConfig()

    def draft(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
        findings: list[ReportFinding],
        validation_errors: list[ReportValidationIssue] | None = None,
        attempt: int = 1,
    ) -> EvidenceBackedReport:
        del validation_errors, attempt
        selected_findings = [
            finding for finding in findings if finding.evidence_ids
        ][: self.config.max_key_findings]
        if not selected_findings and evidence_ledger:
            selected_findings = findings[:1]

        claims = [
            ReportClaim(
                claim_id=f"claim_{index:03d}",
                text=finding.claim,
                evidence_ids=finding.evidence_ids,
                finding_ids=[finding.finding_id],
                confidence=finding.confidence,
            )
            for index, finding in enumerate(selected_findings, start=1)
        ]
        evidence_table = self._evidence_table(evidence_ledger, claims)
        quality_notes = self._quality_notes(dataset_intelligence, selected_findings)
        limitations = self._limitations(selected_findings)
        recommended_next_steps = self._recommended_next_steps(analysis_plan, execution_output)
        title = self._title(user_question)
        executive_summary = self._executive_summary(claims, execution_output)
        sections = [
            ReportSection(
                section_id="section_001",
                title="关键结论",
                content=self._claim_paragraph(claims),
                claim_ids=[claim.claim_id for claim in claims],
                evidence_ids=self._claim_evidence_ids(claims),
            ),
            ReportSection(
                section_id="section_002",
                title="注意事项",
                content=" ".join([*quality_notes, *limitations]) or "当前分析未发现需要特别强调的注意事项。",
                evidence_ids=[item.evidence_id for item in evidence_table],
            ),
        ]
        markdown = self._markdown(
            title=title,
            executive_summary=executive_summary,
            claims=claims,
            evidence_table=evidence_table,
            quality_notes=quality_notes,
            limitations=limitations,
            recommended_next_steps=recommended_next_steps,
        )
        return EvidenceBackedReport(
            report_id=f"report_{execution_output.execution_id}_001",
            title=title,
            user_question=user_question,
            executive_summary=executive_summary,
            key_findings=claims,
            sections=sections,
            evidence_table=evidence_table,
            data_quality_notes=quality_notes,
            limitations=limitations,
            recommended_next_steps=recommended_next_steps,
            markdown=markdown,
        )

    def _title(self, user_question: str) -> str:
        return f"分析报告：{user_question or '数据分析'}"

    def _executive_summary(
        self,
        claims: list[ReportClaim],
        execution_output: AnalysisExecutionOutput,
    ) -> str:
        if not claims:
            return f"执行状态为 {execution_output.status.value}，但没有生成可引用的关键结论。"
        return " ".join(claim.text for claim in claims[:2])

    def _claim_paragraph(self, claims: list[ReportClaim]) -> str:
        if not claims:
            return "没有生成关键结论。"
        return " ".join(f"{claim.text} 证据：{', '.join(claim.evidence_ids)}。" for claim in claims)

    def _quality_notes(
        self,
        dataset_intelligence: DatasetIntelligenceOutput,
        findings: list[ReportFinding],
    ) -> list[str]:
        notes = list(dataset_intelligence.quality_report.summary if dataset_intelligence.quality_report else [])
        notes.extend(finding.claim for finding in findings if finding.finding_type.value == "data_quality")
        return list(dict.fromkeys(notes))[:6]

    def _limitations(self, findings: list[ReportFinding]) -> list[str]:
        limitations: list[str] = []
        for finding in findings:
            limitations.extend(finding.limitations)
        if not limitations:
            limitations.append("结论仅基于当前输入数据。")
        return list(dict.fromkeys(limitations))[:6]

    def _recommended_next_steps(
        self,
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
    ) -> list[str]:
        steps = ["查看图表数据和证据 ID 后再对外使用结论。"]
        if execution_output.status.value != "success":
            steps.insert(0, "存在失败或部分成功的执行步骤，建议先检查执行错误。")
        if analysis_plan.analysis_type.value == "relationship_analysis":
            steps.append("相关结果不能直接解释为因果关系。")
        return steps

    def _evidence_table(
        self,
        evidence_ledger: list[EvidenceItem],
        claims: list[ReportClaim],
    ) -> list[EvidenceReference]:
        used_ids = set(self._claim_evidence_ids(claims))
        references = [
            EvidenceReference(
                evidence_id=evidence.evidence_id,
                evidence_type=evidence.evidence_type.value,
                summary=evidence.summary,
                source_columns=evidence.source_columns,
                calculation_method=evidence.calculation_method,
            )
            for evidence in evidence_ledger
            if evidence.evidence_id in used_ids
        ]
        return references[: self.config.max_evidence_references]

    def _claim_evidence_ids(self, claims: list[ReportClaim]) -> list[str]:
        evidence_ids: list[str] = []
        for claim in claims:
            evidence_ids.extend(claim.evidence_ids)
        return list(dict.fromkeys(evidence_ids))

    def _markdown(
        self,
        *,
        title: str,
        executive_summary: str,
        claims: list[ReportClaim],
        evidence_table: list[EvidenceReference],
        quality_notes: list[str],
        limitations: list[str],
        recommended_next_steps: list[str],
    ) -> str:
        lines = [f"# {title}", "", "## 摘要", executive_summary, "", "## 关键结论"]
        lines.extend(f"- {claim.text} [{', '.join(claim.evidence_ids)}]" for claim in claims)
        if quality_notes:
            lines.extend(["", "## 数据质量"])
            lines.extend(f"- {note}" for note in quality_notes)
        if limitations:
            lines.extend(["", "## 注意事项"])
            lines.extend(f"- {item}" for item in limitations)
        lines.extend(["", "## 证据"])
        lines.extend(f"- {item.evidence_id}: {item.summary} ({item.calculation_method})" for item in evidence_table)
        lines.extend(["", "## 下一步"])
        lines.extend(f"- {step}" for step in recommended_next_steps)
        return "\n".join(lines)


class PromptedReportDraftProvider:
    """LLM-backed report drafting provider."""

    def __init__(self, llm: Any, prompt_template: str, config: ReportWriterConfig | None = None) -> None:
        self.llm = llm
        self.prompt_template = prompt_template
        self.config = config or ReportWriterConfig()

    def draft(
        self,
        *,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
        findings: list[ReportFinding],
        validation_errors: list[ReportValidationIssue] | None = None,
        attempt: int = 1,
    ) -> EvidenceBackedReport:
        baseline = HeuristicReportDraftProvider(self.config).draft(
            user_question=user_question,
            dataset_intelligence=dataset_intelligence,
            analysis_plan=analysis_plan,
            execution_output=execution_output,
            evidence_ledger=evidence_ledger,
            findings=findings,
            validation_errors=validation_errors,
            attempt=attempt,
        )
        context = build_report_context(
            user_question=user_question,
            dataset_intelligence=dataset_intelligence,
            analysis_plan=analysis_plan,
            execution_output=execution_output,
            evidence_ledger=evidence_ledger,
            findings=findings,
            validation_errors=validation_errors,
            config=self.config,
        )
        prompt = self.prompt_template.format(
            attempt=attempt,
            report_context_json=json.dumps(context, ensure_ascii=False),
        )
        content = self._invoke(prompt)
        try:
            language_draft = self._extract_json_object(content)
        except Exception:
            return baseline
        return self._merge_language_draft(baseline, language_draft)

    def _invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    def _extract_json_object(self, content: str) -> dict[str, Any]:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        return json.loads(match.group(0))

    def _merge_language_draft(
        self,
        baseline: EvidenceBackedReport,
        language_draft: dict[str, Any],
    ) -> EvidenceBackedReport:
        claims_by_id = {
            item.get("claim_id"): item
            for item in language_draft.get("key_findings", [])
            if isinstance(item, dict)
        }
        claims = []
        for claim in baseline.key_findings:
            replacement = claims_by_id.get(claim.claim_id) or {}
            text = replacement.get("text")
            if isinstance(text, str) and text.strip() and self._keeps_required_terms(claim.text, text):
                claims.append(claim.model_copy(update={"text": text}))
            else:
                claims.append(claim)

        title = language_draft.get("title")
        summary = language_draft.get("executive_summary")
        next_steps = language_draft.get("recommended_next_steps")
        if not isinstance(title, str) or not title.strip():
            title = baseline.title
        if not isinstance(summary, str) or not summary.strip():
            summary = baseline.executive_summary
        elif not self._keeps_required_terms(baseline.executive_summary, summary):
            summary = baseline.executive_summary
        if not isinstance(next_steps, list):
            next_steps = baseline.recommended_next_steps
        next_steps = [str(item) for item in next_steps if str(item).strip()] or baseline.recommended_next_steps

        helper = HeuristicReportDraftProvider(self.config)
        sections = [
            section.model_copy(update={"content": helper._claim_paragraph(claims)})
            if section.section_id == "section_001"
            else section
            for section in baseline.sections
        ]
        markdown = helper._markdown(
            title=title,
            executive_summary=summary,
            claims=claims,
            evidence_table=baseline.evidence_table,
            quality_notes=baseline.data_quality_notes,
            limitations=baseline.limitations,
            recommended_next_steps=next_steps,
        )
        return baseline.model_copy(
            update={
                "title": title,
                "executive_summary": summary,
                "key_findings": claims,
                "sections": sections,
                "recommended_next_steps": next_steps,
                "markdown": markdown,
            }
        )

    def _keeps_required_terms(self, baseline_text: str, candidate_text: str) -> bool:
        for term in ["Pearson", "Spearman"]:
            if term in baseline_text and term not in candidate_text:
                return False
        return True
