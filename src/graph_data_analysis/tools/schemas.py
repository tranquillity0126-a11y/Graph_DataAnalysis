"""Shared tool contracts for planner prompts and executor dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field

from graph_data_analysis.schemas.common import EvidenceType
from graph_data_analysis.schemas.planning import PlanOperation


@dataclass(frozen=True, slots=True)
class AnalysisToolSpec:
    """LLM-facing and validator-facing contract for one analysis tool."""

    tool_name: str
    operation: PlanOperation
    description: str
    use_cases: list[str]
    required_inputs: dict[str, str]
    optional_inputs: dict[str, str] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    output_schema: dict[str, str] = field(default_factory=dict)
    expected_evidence_type: EvidenceType = EvidenceType.ANALYSIS_RESULT
    default_method: str | None = None

    def to_prompt_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "operation": self.operation.value,
            "description": self.description,
            "use_cases": self.use_cases,
            "required_inputs": self.required_inputs,
            "optional_inputs": self.optional_inputs,
            "constraints": self.constraints,
            "output_schema": self.output_schema,
            "expected_evidence_type": self.expected_evidence_type.value,
            "default_method": self.default_method,
        }


@dataclass(slots=True)
class ToolExecutionOutput:
    """Raw deterministic output from one pandas tool."""

    result: dict
    valid_row_count: int
    warnings: list[str] = field(default_factory=list)
