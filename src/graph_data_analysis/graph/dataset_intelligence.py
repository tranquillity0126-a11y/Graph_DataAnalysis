"""Optional LangGraph wrapper for the Dataset Intelligence Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from graph_data_analysis.schemas.common import RouteDecision


class DatasetIntelligenceGraphState(TypedDict, total=False):
    """Internal state used by the Dataset Intelligence subgraph."""

    dataset_path: str
    sheet_name: str | None
    user_question: str | None
    dataset_id: str
    source_info: Any
    ingestion_report: Any
    dataset_profile: Any
    semantic_schema: Any
    semantic_hints: Any
    quality_report: Any
    capability_matrix: Any
    analysis_constraints: Any
    context_pack: Any
    evidence_ledger: list[Any]
    route_decision: RouteDecision
    dataset_intelligence_output: Any
    errors: list[str]
    warnings: list[str]
    _dataframe: Any
    _original_to_normalized: dict[str, str]


def build_dataset_intelligence_graph():
    """Build a LangGraph subgraph that exposes each internal module as a node.

    The import is intentionally lazy so the deterministic agent can run in
    environments where LangGraph is not installed.
    """

    from langgraph.graph import END, StateGraph

    from graph_data_analysis.dataset_intelligence.capabilities import CapabilityBuilder
    from graph_data_analysis.dataset_intelligence.context import ContextPackBuilder
    from graph_data_analysis.dataset_intelligence.evidence import EvidenceWriter
    from graph_data_analysis.dataset_intelligence.loader import FileLoader
    from graph_data_analysis.dataset_intelligence.profiler import StructuralProfiler
    from graph_data_analysis.dataset_intelligence.quality import QualityAuditor
    from graph_data_analysis.dataset_intelligence.roles import RoleInferenceEngine
    from graph_data_analysis.dataset_intelligence.types import DatasetIntelligenceConfig
    from graph_data_analysis.dataset_intelligence.utils import make_dataset_id
    from graph_data_analysis.schemas.common import FileType
    from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, IngestionReport, SourceInfo

    config = DatasetIntelligenceConfig()
    loader = FileLoader()
    profiler = StructuralProfiler(config)
    role_engine = RoleInferenceEngine(config)
    quality_auditor = QualityAuditor(config)
    capability_builder = CapabilityBuilder()
    context_builder = ContextPackBuilder(config)
    evidence_writer = EvidenceWriter()

    def load_file(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        dataset_path = state["dataset_path"]
        dataset_id = make_dataset_id(dataset_path)
        try:
            loaded = loader.load(
                dataset_path,
                dataset_id=dataset_id,
                sheet_name=state.get("sheet_name"),
            )
        except Exception as exc:
            path = Path(dataset_path)
            file_type = _safe_file_type(path, FileLoader.EXCEL_SUFFIXES)
            source_info = SourceInfo(
                dataset_id=dataset_id,
                file_name=path.name,
                file_path=str(path),
                file_type=file_type,
                sheet_name=state.get("sheet_name"),
                file_size_bytes=path.stat().st_size if path.exists() else None,
            )
            return {
                "dataset_id": dataset_id,
                "source_info": source_info,
                "ingestion_report": IngestionReport(success=False, errors=[str(exc)]),
                "route_decision": RouteDecision.ERROR,
                "errors": [str(exc)],
            }
        update: dict[str, Any] = {
            "dataset_id": loaded.source_info.dataset_id,
            "source_info": loaded.source_info,
            "ingestion_report": loaded.ingestion_report,
            "_dataframe": loaded.dataframe,
            "_original_to_normalized": loaded.original_to_normalized,
            "warnings": loaded.ingestion_report.warnings,
        }
        if not loaded.ingestion_report.success:
            update["route_decision"] = RouteDecision.ERROR
            update["errors"] = loaded.ingestion_report.errors
        elif loaded.dataframe.empty:
            update["route_decision"] = RouteDecision.STOP
            update["errors"] = ["Dataset is empty."]
        return update

    def profile_structure(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        return {
            "dataset_profile": profiler.profile(
                state["_dataframe"],
                original_to_normalized=state.get("_original_to_normalized") or {},
            )
        }

    def infer_roles(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        semantic_schema, semantic_hints = role_engine.infer_with_hints(state["dataset_profile"])
        return {"semantic_schema": semantic_schema, "semantic_hints": semantic_hints}

    def audit_quality(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        return {
            "quality_report": quality_auditor.audit(
                state["dataset_profile"],
                state["semantic_schema"],
            )
        }

    def build_capabilities(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        matrix, constraints = capability_builder.build(
            state["dataset_profile"],
            state["semantic_schema"],
            state["quality_report"],
        )
        return {"capability_matrix": matrix, "analysis_constraints": constraints}

    def build_context_pack(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        return {
            "context_pack": context_builder.build(
                state["_dataframe"],
                dataset_profile=state["dataset_profile"],
                semantic_schema=state["semantic_schema"],
                quality_report=state["quality_report"],
                capability_matrix=state["capability_matrix"],
                analysis_constraints=state["analysis_constraints"],
                user_question=state.get("user_question"),
            )
        }

    def write_evidence(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        evidence = evidence_writer.write_initial_evidence(
            dataset_id=state["dataset_id"],
            dataset_profile=state["dataset_profile"],
            semantic_schema=state["semantic_schema"],
            quality_report=state["quality_report"],
            capability_matrix=state["capability_matrix"],
        )
        return {"evidence_ledger": evidence}

    def finalize(state: DatasetIntelligenceGraphState) -> dict[str, Any]:
        route_decision = _route_decision(state)
        output = DatasetIntelligenceOutput(
            dataset_id=state["dataset_id"],
            source_info=state["source_info"],
            ingestion_report=state["ingestion_report"],
            dataset_profile=state.get("dataset_profile"),
            semantic_schema=state.get("semantic_schema") or [],
            semantic_hints=state.get("semantic_hints") or [],
            quality_report=state.get("quality_report"),
            capability_matrix=state.get("capability_matrix"),
            analysis_constraints=state.get("analysis_constraints"),
            context_pack=state.get("context_pack"),
            initial_evidence=state.get("evidence_ledger") or [],
            route_decision=route_decision,
            errors=state.get("errors") or [],
            warnings=state.get("warnings") or [],
        )
        return {
            "route_decision": route_decision,
            "dataset_intelligence_output": output,
        }

    def route_after_load(state: DatasetIntelligenceGraphState) -> str:
        if state.get("route_decision") in {RouteDecision.ERROR, RouteDecision.STOP}:
            return "finalize"
        return "profile_structure"

    graph = StateGraph(DatasetIntelligenceGraphState)
    graph.add_node("load_file", load_file)
    graph.add_node("profile_structure", profile_structure)
    graph.add_node("infer_roles", infer_roles)
    graph.add_node("audit_quality", audit_quality)
    graph.add_node("build_capabilities", build_capabilities)
    graph.add_node("build_context_pack", build_context_pack)
    graph.add_node("write_evidence", write_evidence)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("load_file")
    graph.add_conditional_edges(
        "load_file",
        route_after_load,
        {
            "profile_structure": "profile_structure",
            "finalize": "finalize",
        },
    )
    graph.add_edge("profile_structure", "infer_roles")
    graph.add_edge("infer_roles", "audit_quality")
    graph.add_edge("audit_quality", "build_capabilities")
    graph.add_edge("build_capabilities", "build_context_pack")
    graph.add_edge("build_context_pack", "write_evidence")
    graph.add_edge("write_evidence", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def _route_decision(state: DatasetIntelligenceGraphState) -> RouteDecision:
    if state.get("errors"):
        return RouteDecision.ERROR
    quality_report = state.get("quality_report")
    if quality_report and quality_report.needs_cleaning:
        return RouteDecision.NEEDS_CLEANING
    ingestion_report = state.get("ingestion_report")
    if (quality_report and quality_report.issues) or (ingestion_report and ingestion_report.warnings):
        return RouteDecision.CONTINUE_WITH_WARNINGS
    return RouteDecision.CONTINUE


def _safe_file_type(path: Path, excel_suffixes: set[str]) -> FileType | None:
    if path.suffix.lower() == ".csv":
        return FileType.CSV
    if path.suffix.lower() in excel_suffixes:
        return FileType.EXCEL
    return None
