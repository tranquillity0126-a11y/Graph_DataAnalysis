"""Context compression for planner prompts."""

from __future__ import annotations

from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput


def build_planner_context(dataset_intelligence: DatasetIntelligenceOutput) -> dict:
    """Build a compact JSON context for planner LLM calls."""

    capability_matrix = dataset_intelligence.capability_matrix
    analysis_constraints = dataset_intelligence.analysis_constraints
    quality_report = dataset_intelligence.quality_report
    context_pack = dataset_intelligence.context_pack

    return {
        "dataset_id": dataset_intelligence.dataset_id,
        "dataset_ref": (
            dataset_intelligence.dataset_ref.model_dump(mode="json")
            if dataset_intelligence.dataset_ref
            else None
        ),
        "dataset_summary": context_pack.dataset_summary if context_pack else None,
        "column_context": (
            [
                column.model_dump(mode="json")
                for column in dataset_intelligence.column_context
            ]
            or (context_pack.column_context if context_pack else [])
        ),
        "field_roles_summary": context_pack.field_roles_summary if context_pack else [],
        "quality_summary": context_pack.quality_summary if context_pack else [],
        "analysis_ready_fields": context_pack.analysis_ready_fields if context_pack else {},
        "sample_rows": context_pack.sample_rows if context_pack else [],
        "recommended_analysis_candidates": (
            context_pack.recommended_analysis_candidates if context_pack else []
        ),
        "allowed_metrics": analysis_constraints.allowed_metrics if analysis_constraints else [],
        "allowed_dimensions": analysis_constraints.allowed_dimensions if analysis_constraints else [],
        "allowed_time_columns": analysis_constraints.allowed_time_columns if analysis_constraints else [],
        "excluded_columns": analysis_constraints.excluded_columns if analysis_constraints else [],
        "required_cleaning_steps": (
            analysis_constraints.required_cleaning_steps if analysis_constraints else []
        ),
        "capability_matrix": (
            {
                name: capabilities.model_dump()
                for name, capabilities in capability_matrix.columns.items()
            }
            if capability_matrix
            else {}
        ),
        "quality_issues": (
            [
                issue.model_dump()
                for issue in quality_report.issues[:20]
            ]
            if quality_report
            else []
        ),
    }
