"""Combined profiling and quality auditing for the first agent."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import pandas as pd

from graph_data_analysis.dataset_intelligence.profiler import StructuralProfiler
from graph_data_analysis.dataset_intelligence.quality import QualityAuditor
from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
from graph_data_analysis.schemas.dataset import DatasetProfile, QualityReport, SemanticColumn


@dataclass(slots=True)
class DataProfileResult:
    """Unified field-material output from profiling and quality auditing."""

    dataset_profile: DatasetProfile
    quality_report: QualityReport


class DataProfiler:
    """Prepare deterministic field materials for downstream LLM planning.

    The first agent is intentionally not a task-level semantic judge. It
    profiles fields, detects quality risks, and leaves metric/dimension/label
    choices to the planner that sees the user's actual question.
    """

    def __init__(self, config: DatasetIntelligenceConfig | None = None) -> None:
        self.config = config or DatasetIntelligenceConfig()
        self.structural_profiler = StructuralProfiler(self.config)
        self.quality_auditor = QualityAuditor(self.config)

    def profile_structure(
        self,
        dataframe: pd.DataFrame,
        *,
        original_to_normalized: Mapping[str, str] | None = None,
    ) -> DatasetProfile:
        """Build table and column profiles from a loaded DataFrame."""

        return self.structural_profiler.profile(
            dataframe,
            original_to_normalized=original_to_normalized,
        )

    def audit_quality(
        self,
        dataset_profile: DatasetProfile,
        semantic_schema: list[SemanticColumn],
    ) -> QualityReport:
        """Audit quality using only structural facts and basic roles."""

        return self.quality_auditor.audit(dataset_profile, semantic_schema)

    def build(
        self,
        dataframe: pd.DataFrame,
        *,
        original_to_normalized: Mapping[str, str] | None = None,
        semantic_schema: list[SemanticColumn] | None = None,
    ) -> DataProfileResult:
        """Convenience wrapper when semantic roles are already available."""

        profile = self.profile_structure(
            dataframe,
            original_to_normalized=original_to_normalized,
        )
        quality = self.audit_quality(profile, semantic_schema or [])
        return DataProfileResult(dataset_profile=profile, quality_report=quality)
