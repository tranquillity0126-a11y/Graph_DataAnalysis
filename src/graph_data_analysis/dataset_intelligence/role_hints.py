"""Optional LLM semantic hints for column role inference."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from graph_data_analysis.schemas.common import ColumnRole
from graph_data_analysis.schemas.dataset import ColumnProfile, ColumnSemanticHint


@dataclass(slots=True)
class ColumnHintContext:
    """Compact context sent to a semantic hint provider."""

    name: str
    physical_type: str
    missing_rate: float
    unique_ratio: float
    sample_values: list[Any]
    top_values: list[Any]
    rule_role: ColumnRole
    rule_confidence: float
    rule_reason: str


class ColumnSemanticHintProvider(Protocol):
    """Provider interface for optional LLM-based column semantics."""

    def infer_hints(
        self,
        columns: Sequence[ColumnHintContext],
        *,
        dataset_summary: str | None = None,
    ) -> list[ColumnSemanticHint]:
        """Return semantic hints for ambiguous columns."""


class NoopColumnSemanticHintProvider:
    """Default provider used when no LLM is configured."""

    def infer_hints(
        self,
        columns: Sequence[ColumnHintContext],
        *,
        dataset_summary: str | None = None,
    ) -> list[ColumnSemanticHint]:
        return []


class PromptedColumnSemanticHintProvider:
    """LLM-backed hint provider using a generic chat-model-like object.

    The object only needs an ``invoke(prompt)`` method. This keeps the core
    agent independent from a specific LLM vendor or LangChain model class.
    """

    def __init__(self, llm: Any, prompt_template: str | None = None) -> None:
        self.llm = llm
        self.prompt_template = prompt_template

    def infer_hints(
        self,
        columns: Sequence[ColumnHintContext],
        *,
        dataset_summary: str | None = None,
    ) -> list[ColumnSemanticHint]:
        if not columns:
            return []
        prompt = self._build_prompt(columns, dataset_summary=dataset_summary)
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        if not isinstance(content, str):
            content = str(content)
        payload = self._extract_json(content)
        hints: list[ColumnSemanticHint] = []
        for item in payload:
            try:
                hints.append(ColumnSemanticHint.model_validate(item))
            except Exception:
                continue
        return hints

    def _build_prompt(
        self,
        columns: Sequence[ColumnHintContext],
        *,
        dataset_summary: str | None,
    ) -> str:
        context = [
            {
                "name": column.name,
                "physical_type": column.physical_type,
                "missing_rate": column.missing_rate,
                "unique_ratio": column.unique_ratio,
                "sample_values": column.sample_values,
                "top_values": column.top_values,
                "rule_role": column.rule_role.value,
                "rule_confidence": column.rule_confidence,
                "rule_reason": column.rule_reason,
            }
            for column in columns
        ]
        roles = [
            ColumnRole.ID.value,
            ColumnRole.TIME.value,
            ColumnRole.FLAG.value,
            ColumnRole.UNKNOWN.value,
        ]
        if self.prompt_template:
            return self.prompt_template.format(
                dataset_summary=dataset_summary or "not provided",
                columns_json=json.dumps(context, ensure_ascii=False),
            )
        return (
            "You are helping infer semantic roles for tabular data columns.\n"
            "Return only a JSON array. Do not include markdown.\n"
            "Allowed roles: " + ", ".join(roles) + ".\n"
            "Use the LLM only for semantic hints from names and sample values; "
            "do not override hard evidence such as physical type or uniqueness.\n"
            "Each item must contain: name, suggested_role, confidence, reason, "
            "business_meaning, alternative_roles.\n"
            f"Dataset summary: {dataset_summary or 'not provided'}\n"
            f"Columns: {json.dumps(context, ensure_ascii=False)}"
        )

    def _extract_json(self, content: str) -> list[dict[str, Any]]:
        match = re.search(r"\[[\s\S]*\]", content)
        if not match:
            return []
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]


def build_hint_context(
    column: ColumnProfile,
    *,
    rule_role: ColumnRole,
    rule_confidence: float,
    rule_reason: str,
) -> ColumnHintContext:
    """Build compact, non-sensitive column context for an LLM hint provider."""

    return ColumnHintContext(
        name=column.name,
        physical_type=column.physical_type.value,
        missing_rate=column.missing_rate,
        unique_ratio=column.unique_ratio,
        sample_values=column.sample_values[:5],
        top_values=[value.value for value in column.top_values[:5]],
        rule_role=rule_role,
        rule_confidence=rule_confidence,
        rule_reason=rule_reason,
    )
