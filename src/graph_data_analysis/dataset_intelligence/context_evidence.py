"""Build the first agent's LLM context and initial evidence together."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from graph_data_analysis.dataset_intelligence.context import ContextPackBuilder
from graph_data_analysis.dataset_intelligence.evidence import EvidenceWriter
from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.schemas.dataset import (
    AnalysisConstraints,
    CapabilityMatrix,
    ContextPack,
    DatasetProfile,
    EvidenceItem,
    QualityReport,
    SemanticColumn,
)


@dataclass(slots=True)
class ContextEvidencePack:
    """Combined downstream package from the first agent."""

    context_pack: ContextPack
    initial_evidence: list[EvidenceItem]


class ContextEvidencePackBuilder:
    """Create compact planner context and traceable initial evidence."""

    def __init__(self, config: DatasetIntelligenceConfig | None = None) -> None:
        self.config = config or DatasetIntelligenceConfig()
        self.context_builder = ContextPackBuilder(self.config)
        self.evidence_writer = EvidenceWriter()

    def build(
        self,
        dataframe: pd.DataFrame,
        *,
        dataset_id: str,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
        quality_report: QualityReport,
        capability_matrix: CapabilityMatrix,
        analysis_constraints: AnalysisConstraints,
        user_question: str | None = None,
    ) -> ContextEvidencePack:
        context_pack = self.context_builder.build(
            dataframe,
            dataset_profile=dataset_profile,
            semantic_schema=semantic_schema,
            quality_report=quality_report,
            capability_matrix=capability_matrix,
            analysis_constraints=analysis_constraints,
            user_question=user_question,
        )
        evidence = self.evidence_writer.write_initial_evidence(
            dataset_id=dataset_id,
            dataset_profile=dataset_profile,
            semantic_schema=semantic_schema,
            quality_report=quality_report,
            capability_matrix=capability_matrix,
        )
        return ContextEvidencePack(context_pack=context_pack, initial_evidence=evidence)
