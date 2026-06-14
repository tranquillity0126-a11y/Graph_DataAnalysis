"""LangGraph subgraph for the Analysis Executor Agent."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.analysis_executor.evidence import ExecutionEvidenceWriter
from graph_data_analysis.analysis_executor.operations import StepOperationExecutor
from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig, ExecutorGraphState
from graph_data_analysis.analysis_executor.validator import StepResultValidator
from graph_data_analysis.dataset_intelligence.loader import FileLoader
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput, ExecutionStatus


def build_analysis_executor_graph(
    *,
    config: AnalysisExecutorConfig | None = None,
    operation_executor: StepOperationExecutor | None = None,
    result_validator: StepResultValidator | None = None,
    evidence_writer: ExecutionEvidenceWriter | None = None,
):
    """Build the executor subgraph.

    LangGraph is imported lazily so deterministic execution remains available
    even when LangGraph is not installed in a local environment.
    """

    from langgraph.graph import END, StateGraph

    resolved_config = config or AnalysisExecutorConfig()
    resolved_operation_executor = operation_executor or StepOperationExecutor(resolved_config)
    resolved_result_validator = result_validator or StepResultValidator(resolved_config)
    resolved_evidence_writer = evidence_writer or ExecutionEvidenceWriter()

    def prepare_execution(state: ExecutorGraphState) -> dict[str, Any]:
        plan = state["analysis_plan"]
        if not plan.validation.is_valid:
            return {
                "failed": True,
                "errors": [*state.get("errors", []), "Analysis plan is not valid and cannot be executed."],
            }
        if not plan.steps:
            return {
                "failed": True,
                "errors": [*state.get("errors", []), "Analysis plan contains no executable steps."],
            }
        loader = FileLoader()
        try:
            loaded = loader.load(
                state["dataset_path"],
                dataset_id=state["dataset_intelligence"].dataset_id,
                sheet_name=state.get("sheet_name"),
            )
        except Exception as exc:
            return {
                "failed": True,
                "errors": [*state.get("errors", []), f"Failed to load dataset for execution: {exc}"],
            }
        if not loaded.ingestion_report.success:
            return {
                "failed": True,
                "errors": [*state.get("errors", []), *loaded.ingestion_report.errors],
                "warnings": [*state.get("warnings", []), *loaded.ingestion_report.warnings],
            }
        return {
            "dataframe": loaded.dataframe,
            "current_step_index": 0,
            "failed": False,
            "warnings": [*state.get("warnings", []), *loaded.ingestion_report.warnings],
        }

    def execute_next_step(state: ExecutorGraphState) -> dict[str, Any]:
        step = state["analysis_plan"].steps[int(state.get("current_step_index", 0))]
        step_result = resolved_operation_executor.execute(state["dataframe"], step)
        return {"current_step_result": step_result}

    def validate_step_result(state: ExecutorGraphState) -> dict[str, Any]:
        step_result = state["current_step_result"]
        validation = resolved_result_validator.validate(step_result)
        return {
            "current_validation": validation,
            "current_step_result": step_result.model_copy(update={"validation": validation}),
        }

    def write_step_evidence(state: ExecutorGraphState) -> dict[str, Any]:
        index = int(state.get("current_step_index", 0))
        step = state["analysis_plan"].steps[index]
        step_result = state["current_step_result"]
        evidence = resolved_evidence_writer.write(
            plan=state["analysis_plan"],
            step=step,
            step_result=step_result,
        )
        step_result = step_result.model_copy(update={"evidence_id": evidence.evidence_id})
        return {
            "step_results": [*state.get("step_results", []), step_result],
            "new_evidence": [*state.get("new_evidence", []), evidence],
            "current_step_index": index + 1,
            "warnings": [*state.get("warnings", []), *step_result.warnings],
        }

    def record_failed_step(state: ExecutorGraphState) -> dict[str, Any]:
        index = int(state.get("current_step_index", 0))
        step_result = state["current_step_result"]
        validation = state["current_validation"]
        validation_errors = [issue.message for issue in validation.issues]
        return {
            "step_results": [*state.get("step_results", []), step_result],
            "current_step_index": index + 1,
            "failed": True,
            "errors": [*state.get("errors", []), *step_result.errors, *validation_errors],
            "warnings": [*state.get("warnings", []), *step_result.warnings],
        }

    def finalize_execution(state: ExecutorGraphState) -> dict[str, Any]:
        plan = state["analysis_plan"]
        step_results = state.get("step_results", [])
        output = AnalysisExecutionOutput(
            execution_id=f"exec_{plan.plan_id}_001",
            plan_id=plan.plan_id,
            status=_status(step_results, len(plan.steps)),
            step_results=step_results,
            new_evidence=state.get("new_evidence", []),
            errors=state.get("errors", []),
            warnings=state.get("warnings", []),
        )
        return {"execution_output": output}

    def route_after_prepare(state: ExecutorGraphState) -> str:
        if state.get("failed"):
            return "finalize_execution"
        return "execute_next_step"

    def route_after_validation(state: ExecutorGraphState) -> str:
        validation = state["current_validation"]
        if validation.is_valid:
            return "write_step_evidence"
        return "record_failed_step"

    def route_after_step(state: ExecutorGraphState) -> str:
        if state.get("failed") and resolved_config.stop_on_step_failure:
            return "finalize_execution"
        if int(state.get("current_step_index", 0)) >= len(state["analysis_plan"].steps):
            return "finalize_execution"
        return "execute_next_step"

    graph = StateGraph(ExecutorGraphState)
    graph.add_node("prepare_execution", prepare_execution)
    graph.add_node("execute_next_step", execute_next_step)
    graph.add_node("validate_step_result", validate_step_result)
    graph.add_node("write_step_evidence", write_step_evidence)
    graph.add_node("record_failed_step", record_failed_step)
    graph.add_node("finalize_execution", finalize_execution)

    graph.set_entry_point("prepare_execution")
    graph.add_conditional_edges(
        "prepare_execution",
        route_after_prepare,
        {
            "execute_next_step": "execute_next_step",
            "finalize_execution": "finalize_execution",
        },
    )
    graph.add_edge("execute_next_step", "validate_step_result")
    graph.add_conditional_edges(
        "validate_step_result",
        route_after_validation,
        {
            "write_step_evidence": "write_step_evidence",
            "record_failed_step": "record_failed_step",
        },
    )
    graph.add_conditional_edges(
        "write_step_evidence",
        route_after_step,
        {
            "execute_next_step": "execute_next_step",
            "finalize_execution": "finalize_execution",
        },
    )
    graph.add_conditional_edges(
        "record_failed_step",
        route_after_step,
        {
            "execute_next_step": "execute_next_step",
            "finalize_execution": "finalize_execution",
        },
    )
    graph.add_edge("finalize_execution", END)
    return graph.compile()


def _status(step_results, expected_step_count: int) -> ExecutionStatus:
    if not step_results:
        return ExecutionStatus.FAILED
    successful_count = sum(1 for result in step_results if result.validation and result.validation.is_valid)
    if successful_count == expected_step_count:
        return ExecutionStatus.SUCCESS
    if successful_count > 0:
        return ExecutionStatus.PARTIAL_SUCCESS
    return ExecutionStatus.FAILED
