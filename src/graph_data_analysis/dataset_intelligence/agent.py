"""Dataset Intelligence Agent orchestration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from graph_data_analysis.dataset_intelligence.capabilities import CapabilityBuilder
from graph_data_analysis.dataset_intelligence.context_evidence import ContextEvidencePackBuilder
from graph_data_analysis.dataset_intelligence.data_profiler import DataProfiler
from graph_data_analysis.dataset_intelligence.loader import FileLoader
from graph_data_analysis.dataset_intelligence.role_hints import ColumnSemanticHintProvider
from graph_data_analysis.dataset_intelligence.roles import RoleInferenceEngine
from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig, LoadedDataset
from graph_data_analysis.dataset_intelligence.utils import make_dataset_id
from graph_data_analysis.schemas.common import ColumnRole, FileType, RouteDecision
from graph_data_analysis.schemas.dataset import (
    CapabilityMatrix,
    ColumnContext,
    DatasetIntelligenceOutput,
    DatasetProfile,
    DatasetRef,
    IngestionReport,
    QualityReport,
    SemanticColumn,
    SourceInfo,
)


class DatasetIntelligenceAgent:
    """Run the full first-agent pipeline for one CSV or Excel dataset."""

    def __init__(
        self,
        config: DatasetIntelligenceConfig | None = None,
        role_hint_provider: ColumnSemanticHintProvider | None = None,
    ) -> None:
        resolved_config = config or DatasetIntelligenceConfig()
        if role_hint_provider is not None and not resolved_config.enable_llm_role_hints:
            resolved_config = replace(resolved_config, enable_llm_role_hints=True)
        self.config = resolved_config
        self.loader = FileLoader()
        self.data_profiler = DataProfiler(self.config)
        self.role_engine = RoleInferenceEngine(self.config, hint_provider=role_hint_provider)
        self.capability_builder = CapabilityBuilder()
        self.context_evidence_builder = ContextEvidencePackBuilder(self.config)

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | None = None,
        config: DatasetIntelligenceConfig | None = None,
    ) -> "DatasetIntelligenceAgent":
        """Create an agent with an LLM role-hint provider from environment config."""

        from llm.config import load_llm_config
        from llm.factory import create_role_hint_provider

        llm_config = load_llm_config(env_file)
        return cls(
            config=config,
            role_hint_provider=create_role_hint_provider(llm_config),
        )

    def run(
        self,
        dataset_path: str,
        *,
        sheet_name: str | None = None,
        user_question: str | None = None,
    ) -> DatasetIntelligenceOutput:
        dataset_id = make_dataset_id(dataset_path)
        try:
            loaded = self.loader.load(dataset_path, dataset_id=dataset_id, sheet_name=sheet_name)
        except Exception as exc:
            return self._error_output(dataset_path, dataset_id, sheet_name, str(exc))

        if not loaded.ingestion_report.success:
            return DatasetIntelligenceOutput(
                dataset_id=dataset_id,
                source_info=loaded.source_info,
                ingestion_report=loaded.ingestion_report,
                route_decision=RouteDecision.ERROR,
                errors=loaded.ingestion_report.errors,
                warnings=loaded.ingestion_report.warnings,
            )

        if loaded.dataframe.empty:
            return DatasetIntelligenceOutput(
                dataset_id=dataset_id,
                source_info=loaded.source_info,
                dataset_ref=self._dataset_ref(loaded, row_count=0, column_count=0),
                ingestion_report=loaded.ingestion_report,
                route_decision=RouteDecision.STOP,
                errors=["Dataset is empty."],
                warnings=loaded.ingestion_report.warnings,
            )

        return self._run_loaded_dataset(loaded, user_question=user_question)

    def _run_loaded_dataset(
        self,
        loaded: LoadedDataset,
        *,
        user_question: str | None,
    ) -> DatasetIntelligenceOutput:
        profile = self.data_profiler.profile_structure(
            loaded.dataframe,
            original_to_normalized=loaded.original_to_normalized,
        )
        semantic_schema, semantic_hints = self.role_engine.infer_with_hints(profile)
        quality_report = self.data_profiler.audit_quality(profile, semantic_schema)
        capability_matrix, analysis_constraints = self.capability_builder.build(
            profile,
            semantic_schema,
            quality_report,
        )
        column_context = self._column_context(
            profile,
            semantic_schema=semantic_schema,
            quality_report=quality_report,
            capability_matrix=capability_matrix,
        )
        context_evidence = self.context_evidence_builder.build(
            loaded.dataframe,
            dataset_id=loaded.source_info.dataset_id,
            dataset_profile=profile,
            semantic_schema=semantic_schema,
            quality_report=quality_report,
            capability_matrix=capability_matrix,
            analysis_constraints=analysis_constraints,
            user_question=user_question,
        )
        route_decision = self._route_decision(quality_report, loaded.ingestion_report)
        warnings = [
            *loaded.ingestion_report.warnings,
            *analysis_constraints.warnings[:8],
        ]
        return DatasetIntelligenceOutput(
            dataset_id=loaded.source_info.dataset_id,
            source_info=loaded.source_info,
            dataset_ref=self._dataset_ref(
                loaded,
                row_count=profile.row_count,
                column_count=profile.column_count,
            ),
            ingestion_report=loaded.ingestion_report,
            dataset_profile=profile,
            column_context=column_context,
            semantic_schema=semantic_schema,
            semantic_hints=semantic_hints,
            quality_report=quality_report,
            capability_matrix=capability_matrix,
            analysis_constraints=analysis_constraints,
            context_pack=context_evidence.context_pack,
            initial_evidence=context_evidence.initial_evidence,
            route_decision=route_decision,
            errors=[],
            warnings=warnings,
        )

    def _dataset_ref(
        self,
        loaded: LoadedDataset,
        *,
        row_count: int,
        column_count: int,
    ) -> DatasetRef:
        return DatasetRef(
            dataset_id=loaded.source_info.dataset_id,
            source_path=loaded.source_info.file_path,
            file_hash=loaded.source_info.file_hash,
            storage_type="local_file",
            cache_key=f"dataset:{loaded.source_info.dataset_id}:{loaded.source_info.file_hash or 'no_hash'}",
            row_count=row_count,
            column_count=column_count,
            column_index={
                str(column): index
                for index, column in enumerate(loaded.dataframe.columns)
            },
        )

    def _column_context(
        self,
        profile: DatasetProfile,
        *,
        semantic_schema: list[SemanticColumn],
        quality_report: QualityReport,
        capability_matrix: CapabilityMatrix,
    ) -> list[ColumnContext]:
        semantic_by_name = {column.name: column for column in semantic_schema}
        quality_by_column: dict[str, list[str]] = {}
        for issue in quality_report.issues:
            if issue.column:
                quality_by_column.setdefault(issue.column, []).append(issue.evidence)
        contexts: list[ColumnContext] = []
        for column in profile.column_profiles:
            semantic = semantic_by_name.get(column.name)
            capabilities = capability_matrix.columns.get(column.name)
            capability_flags = self._capability_flags(capabilities)
            basic_hints = []
            if semantic and semantic.primary_role.value != "unknown":
                basic_hints.append(f"basic_role={semantic.primary_role.value}")
            if capabilities:
                basic_hints.extend(capabilities.reasons[:3])
            contexts.append(
                ColumnContext(
                    name=column.name,
                    original_name=column.original_name,
                    physical_type=column.physical_type,
                    pandas_dtype=column.pandas_dtype,
                    missing_rate=column.missing_rate,
                    unique_count=column.unique_count,
                    unique_ratio=column.unique_ratio,
                    sample_values=column.sample_values,
                    top_values=column.top_values,
                    numeric_stats=column.numeric_stats,
                    datetime_stats=column.datetime_stats,
                    text_stats=column.text_stats,
                    quality_risks=quality_by_column.get(column.name, []),
                    basic_role=semantic.primary_role if semantic else ColumnRole.UNKNOWN,
                    basic_hints=basic_hints,
                    capability_flags=capability_flags,
                    capability_reasons=capabilities.reasons if capabilities else [],
                )
            )
        return contexts

    def _capability_flags(self, capabilities) -> list[str]:
        if capabilities is None:
            return []
        flags = [
            "can_filter",
            "can_group_by",
            "can_aggregate",
            "can_rank",
            "can_correlate",
            "can_time_series",
            "can_be_label",
            "can_search_entity",
            "can_describe_text",
            "can_plot_bar",
            "can_plot_line",
            "can_plot_scatter",
            "can_plot_histogram",
        ]
        return [flag for flag in flags if getattr(capabilities, flag, False)]

    def _route_decision(
        self,
        quality_report,
        ingestion_report: IngestionReport,
    ) -> RouteDecision:
        if ingestion_report.errors:
            return RouteDecision.ERROR
        if quality_report.needs_cleaning:
            return RouteDecision.NEEDS_CLEANING
        if quality_report.issues or ingestion_report.warnings:
            return RouteDecision.CONTINUE_WITH_WARNINGS
        return RouteDecision.CONTINUE

    def _error_output(
        self,
        dataset_path: str,
        dataset_id: str,
        sheet_name: str | None,
        error: str,
    ) -> DatasetIntelligenceOutput:
        path = Path(dataset_path)
        file_type = self._safe_file_type(path)
        source_info = SourceInfo(
            dataset_id=dataset_id,
            file_name=path.name,
            file_path=str(path),
            file_type=file_type,
            sheet_name=sheet_name,
            file_size_bytes=path.stat().st_size if path.exists() else None,
        )
        return DatasetIntelligenceOutput(
            dataset_id=dataset_id,
            source_info=source_info,
            ingestion_report=IngestionReport(success=False, errors=[error]),
            route_decision=RouteDecision.ERROR,
            errors=[error],
        )

    def _safe_file_type(self, path: Path) -> FileType | None:
        if path.suffix.lower() == ".csv":
            return FileType.CSV
        if path.suffix.lower() in FileLoader.EXCEL_SUFFIXES:
            return FileType.EXCEL
        return None


def run_dataset_intelligence(
    dataset_path: str,
    *,
    sheet_name: str | None = None,
    user_question: str | None = None,
) -> DatasetIntelligenceOutput:
    """Convenience function for scripts and graph nodes."""

    return DatasetIntelligenceAgent().run(
        dataset_path,
        sheet_name=sheet_name,
        user_question=user_question,
    )
