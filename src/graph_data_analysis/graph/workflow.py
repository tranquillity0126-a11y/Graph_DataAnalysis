"""Top-level workflow connecting dataset intelligence, planning, execution, and reporting."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.analysis_executor import AnalysisExecutorAgent
from graph_data_analysis.analysis_planner import AnalysisPlannerAgent
from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent
from graph_data_analysis.report_writer import ReportWriterAgent
from graph_data_analysis.schemas.common import RouteDecision
from graph_data_analysis.schemas.execution import ExecutionStatus
from graph_data_analysis.schemas.reporting import ReportStatus
from graph_data_analysis.schemas.state import AnalysisState
from graph_data_analysis.schemas.workflow import DataAnalysisWorkflowOutput, WorkflowStatus


class DataAnalysisWorkflow:
    """Run the current multi-agent workflow.

    The workflow currently connects:

    1. Dataset Intelligence Agent
    2. Analysis Planner Agent
    3. Analysis Executor Agent
    4. Report Writer Agent
    """

    def __init__(
        self,
        *,
        dataset_agent: DatasetIntelligenceAgent | None = None,
        planner_agent: AnalysisPlannerAgent | None = None,
        executor_agent: AnalysisExecutorAgent | None = None,
        report_agent: ReportWriterAgent | None = None,
        prefer_langgraph: bool = True,
    ) -> None:
        self.dataset_agent = dataset_agent or DatasetIntelligenceAgent()
        self.planner_agent = planner_agent or AnalysisPlannerAgent()
        self.executor_agent = executor_agent or AnalysisExecutorAgent()
        self.report_agent = report_agent or ReportWriterAgent()
        self.prefer_langgraph = prefer_langgraph

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | None = None,
        enable_role_hints: bool = False,
        enable_planner: bool = False,
        enable_failure_diagnosis: bool = False,
        enable_report: bool = False,
        prefer_langgraph: bool = True,
    ) -> "DataAnalysisWorkflow":
        """Create a workflow with selected LLM-backed agents.

        This method reads the shared LLM config only when explicitly called.
        Callers can enable LLM support per stage while keeping other stages
        deterministic.
        """

        dataset_agent = (
            DatasetIntelligenceAgent.from_env(env_file=env_file)
            if enable_role_hints
            else DatasetIntelligenceAgent()
        )
        planner_agent = (
            AnalysisPlannerAgent.from_env(env_file=env_file)
            if enable_planner
            else AnalysisPlannerAgent()
        )
        report_agent = (
            ReportWriterAgent.from_env(env_file=env_file)
            if enable_report
            else ReportWriterAgent()
        )
        executor_agent = (
            AnalysisExecutorAgent.from_env(env_file=env_file)
            if enable_failure_diagnosis
            else AnalysisExecutorAgent()
        )
        return cls(
            dataset_agent=dataset_agent,
            planner_agent=planner_agent,
            executor_agent=executor_agent,
            report_agent=report_agent,
            prefer_langgraph=prefer_langgraph,
        )

    def run(
        self,
        *,
        dataset_path: str,
        user_question: str,
        sheet_name: str | None = None,
    ) -> DataAnalysisWorkflowOutput:
        if self.prefer_langgraph:
            try:
                graph = build_data_analysis_workflow(
                    dataset_agent=self.dataset_agent,
                    planner_agent=self.planner_agent,
                    executor_agent=self.executor_agent,
                    report_agent=self.report_agent,
                )
                result = graph.invoke(
                    {
                        "dataset_path": dataset_path,
                        "sheet_name": sheet_name,
                        "user_question": user_question,
                        "errors": [],
                        "warnings": [],
                    }
                )
                return result["workflow_output"]
            except ImportError:
                pass
            except Exception:
                return self._run_sequential(
                    dataset_path=dataset_path,
                    user_question=user_question,
                    sheet_name=sheet_name,
                )
        return self._run_sequential(
            dataset_path=dataset_path,
            user_question=user_question,
            sheet_name=sheet_name,
        )

    def _run_sequential(
        self,
        *,
        dataset_path: str,
        user_question: str,
        sheet_name: str | None,
    ) -> DataAnalysisWorkflowOutput:
        dataset_output = self.dataset_agent.run(
            dataset_path,
            sheet_name=sheet_name,
            user_question=user_question,
        )
        if dataset_output.route_decision in {RouteDecision.ERROR, RouteDecision.STOP}:
            return DataAnalysisWorkflowOutput(
                status=WorkflowStatus.DATASET_FAILED,
                dataset_intelligence=dataset_output,
                errors=dataset_output.errors,
                warnings=dataset_output.warnings,
            )

        planner_output = self.planner_agent.run(
            user_question=user_question,
            dataset_intelligence=dataset_output,
        )
        evidence_ledger = [*dataset_output.initial_evidence]
        if not planner_output.plan or not planner_output.validation_result or not planner_output.validation_result.is_valid:
            return DataAnalysisWorkflowOutput(
                status=WorkflowStatus.PLANNING_FAILED,
                dataset_intelligence=dataset_output,
                planner_output=planner_output,
                evidence_ledger=evidence_ledger,
                errors=[*dataset_output.errors, *planner_output.errors],
                warnings=[*dataset_output.warnings, *planner_output.warnings],
            )

        executor_output = self.executor_agent.run(
            dataset_path=dataset_path,
            sheet_name=sheet_name,
            dataset_intelligence=dataset_output,
            analysis_plan=planner_output.plan,
            evidence_ledger=evidence_ledger,
        )
        if executor_output.status == ExecutionStatus.FAILED:
            feedback_question = _question_with_execution_feedback(user_question, executor_output)
            retry_planner_output = self.planner_agent.run(
                user_question=feedback_question,
                dataset_intelligence=dataset_output,
            )
            if retry_planner_output.plan and retry_planner_output.validation_result and retry_planner_output.validation_result.is_valid:
                planner_output = retry_planner_output
                executor_output = self.executor_agent.run(
                    dataset_path=dataset_path,
                    sheet_name=sheet_name,
                    dataset_intelligence=dataset_output,
                    analysis_plan=planner_output.plan,
                    evidence_ledger=evidence_ledger,
                )
        evidence_ledger.extend(executor_output.new_evidence)
        if executor_output.status == ExecutionStatus.FAILED:
            return DataAnalysisWorkflowOutput(
                status=WorkflowStatus.EXECUTION_FAILED,
                dataset_intelligence=dataset_output,
                planner_output=planner_output,
                executor_output=executor_output,
                evidence_ledger=evidence_ledger,
                errors=[*dataset_output.errors, *planner_output.errors, *executor_output.errors],
                warnings=[
                    *dataset_output.warnings,
                    *planner_output.warnings,
                    *executor_output.warnings,
                    "执行失败后已尝试回到计划器重新规划一次。",
                ],
            )

        report_output = self.report_agent.run(
            user_question=user_question,
            dataset_intelligence=dataset_output,
            analysis_plan=planner_output.plan,
            execution_output=executor_output,
            evidence_ledger=evidence_ledger,
        )
        return DataAnalysisWorkflowOutput(
            status=_workflow_status_from_report(report_output.status),
            dataset_intelligence=dataset_output,
            planner_output=planner_output,
            executor_output=executor_output,
            report_output=report_output,
            evidence_ledger=evidence_ledger,
            errors=[*dataset_output.errors, *planner_output.errors, *executor_output.errors, *report_output.errors],
            warnings=[*dataset_output.warnings, *planner_output.warnings, *executor_output.warnings, *report_output.warnings],
        )


def build_data_analysis_workflow(
    *,
    dataset_agent: DatasetIntelligenceAgent | None = None,
    planner_agent: AnalysisPlannerAgent | None = None,
    executor_agent: AnalysisExecutorAgent | None = None,
    report_agent: ReportWriterAgent | None = None,
):
    """Build the top-level LangGraph workflow for the current multi-agent system."""

    from langgraph.graph import END, StateGraph

    resolved_dataset_agent = dataset_agent or DatasetIntelligenceAgent()
    resolved_planner_agent = planner_agent or AnalysisPlannerAgent()
    resolved_executor_agent = executor_agent or AnalysisExecutorAgent()
    resolved_report_agent = report_agent or ReportWriterAgent()

    def run_dataset_intelligence(state: AnalysisState) -> dict[str, Any]:
        dataset_output = resolved_dataset_agent.run(
            state["dataset_path"],
            sheet_name=state.get("sheet_name"),
            user_question=state.get("user_question"),
        )
        return {
            "dataset_id": dataset_output.dataset_id,
            "dataset_intelligence_output": dataset_output,
            "source_info": dataset_output.source_info,
            "ingestion_report": dataset_output.ingestion_report,
            "dataset_profile": dataset_output.dataset_profile,
            "semantic_schema": dataset_output.semantic_schema,
            "semantic_hints": dataset_output.semantic_hints,
            "quality_report": dataset_output.quality_report,
            "capability_matrix": dataset_output.capability_matrix,
            "analysis_constraints": dataset_output.analysis_constraints,
            "context_pack": dataset_output.context_pack,
            "evidence_ledger": dataset_output.initial_evidence,
            "route_decision": dataset_output.route_decision,
            "errors": dataset_output.errors,
            "warnings": dataset_output.warnings,
        }

    def run_analysis_planner(state: AnalysisState) -> dict[str, Any]:
        user_question = state.get("user_question") or ""
        if state.get("execution_feedback"):
            user_question = f"{user_question}\n\n上一次执行失败诊断：{state['execution_feedback']}\n请修正分析计划。"
        planner_output = resolved_planner_agent.run(
            user_question=user_question,
            dataset_intelligence=state["dataset_intelligence_output"],
        )
        result = {
            "planner_output": planner_output,
            "errors": planner_output.errors,
            "warnings": planner_output.warnings,
        }
        if planner_output.plan is not None:
            result["analysis_plan"] = planner_output.plan
        return result

    def run_analysis_executor(state: AnalysisState) -> dict[str, Any]:
        executor_output = resolved_executor_agent.run(
            dataset_path=state["dataset_path"],
            sheet_name=state.get("sheet_name"),
            dataset_intelligence=state["dataset_intelligence_output"],
            analysis_plan=state["analysis_plan"],
            evidence_ledger=state.get("evidence_ledger") or [],
        )
        result = {
            "execution_output": executor_output,
            "evidence_ledger": executor_output.new_evidence,
            "errors": executor_output.errors,
            "warnings": executor_output.warnings,
        }
        if executor_output.status == ExecutionStatus.FAILED:
            result["replan_attempts"] = int(state.get("replan_attempts", 0)) + 1
            result["execution_feedback"] = _execution_feedback_text(executor_output)
            result["warnings"] = [
                *executor_output.warnings,
                "执行失败后将回到计划器重新规划一次。",
            ]
        return result

    def run_report_writer(state: AnalysisState) -> dict[str, Any]:
        report_output = resolved_report_agent.run(
            user_question=state.get("user_question") or "",
            dataset_intelligence=state["dataset_intelligence_output"],
            analysis_plan=state["analysis_plan"],
            execution_output=state["execution_output"],
            evidence_ledger=state.get("evidence_ledger") or [],
        )
        return {
            "report_output": report_output,
            "errors": report_output.errors,
            "warnings": report_output.warnings,
        }

    def finalize(state: AnalysisState) -> dict[str, Any]:
        dataset_output = state.get("dataset_intelligence_output")
        planner_output = state.get("planner_output")
        executor_output = state.get("execution_output")
        report_output = state.get("report_output")
        if dataset_output is None:
            status = WorkflowStatus.DATASET_FAILED
        elif dataset_output.route_decision in {RouteDecision.ERROR, RouteDecision.STOP}:
            status = WorkflowStatus.DATASET_FAILED
        elif not planner_output or not planner_output.plan or not planner_output.validation_result or not planner_output.validation_result.is_valid:
            status = WorkflowStatus.PLANNING_FAILED
        elif executor_output is None:
            status = WorkflowStatus.PLANNED
        elif report_output is None:
            status = _workflow_status_from_execution(executor_output.status)
        else:
            status = _workflow_status_from_report(report_output.status)

        output = DataAnalysisWorkflowOutput(
            status=status,
            dataset_intelligence=dataset_output,
            planner_output=planner_output,
            executor_output=executor_output,
            report_output=report_output,
            evidence_ledger=state.get("evidence_ledger") or [],
            errors=state.get("errors") or [],
            warnings=state.get("warnings") or [],
        )
        return {"workflow_output": output}

    def route_after_dataset(state: AnalysisState) -> str:
        route_decision = state.get("route_decision")
        if route_decision in {RouteDecision.ERROR, RouteDecision.STOP}:
            return "finalize"
        return "analysis_planner"

    def route_after_planner(state: AnalysisState) -> str:
        planner_output = state.get("planner_output")
        if planner_output and planner_output.plan and planner_output.validation_result and planner_output.validation_result.is_valid:
            return "analysis_executor"
        return "finalize"

    def route_after_executor(state: AnalysisState) -> str:
        executor_output = state.get("execution_output")
        if executor_output and executor_output.status in {ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL_SUCCESS}:
            return "report_writer"
        if executor_output and executor_output.status == ExecutionStatus.FAILED and int(state.get("replan_attempts", 0)) <= 1:
            return "analysis_planner"
        return "finalize"

    graph = StateGraph(AnalysisState)
    graph.add_node("dataset_intelligence", run_dataset_intelligence)
    graph.add_node("analysis_planner", run_analysis_planner)
    graph.add_node("analysis_executor", run_analysis_executor)
    graph.add_node("report_writer", run_report_writer)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("dataset_intelligence")
    graph.add_conditional_edges(
        "dataset_intelligence",
        route_after_dataset,
        {
            "analysis_planner": "analysis_planner",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "analysis_planner",
        route_after_planner,
        {
            "analysis_executor": "analysis_executor",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "analysis_executor",
        route_after_executor,
        {
            "analysis_planner": "analysis_planner",
            "report_writer": "report_writer",
            "finalize": "finalize",
        },
    )
    graph.add_edge("report_writer", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def _workflow_status_from_execution(status: ExecutionStatus) -> WorkflowStatus:
    if status == ExecutionStatus.SUCCESS:
        return WorkflowStatus.EXECUTED
    if status == ExecutionStatus.PARTIAL_SUCCESS:
        return WorkflowStatus.EXECUTION_PARTIAL
    return WorkflowStatus.EXECUTION_FAILED


def _workflow_status_from_report(status: ReportStatus) -> WorkflowStatus:
    if status == ReportStatus.VALIDATED:
        return WorkflowStatus.REPORTED
    return WorkflowStatus.REPORT_FAILED


def _question_with_execution_feedback(user_question: str, execution_output) -> str:
    feedback = _execution_feedback_text(execution_output)
    if not feedback:
        return user_question
    return (
        f"{user_question}\n\n"
        f"上一次执行失败诊断：{feedback}\n"
        "请修正分析计划。"
    )


def _execution_feedback_text(execution_output) -> str:
    if execution_output.failure_report:
        report = execution_output.failure_report
        diagnosis = report.diagnosis
        parts = [
            f"category={diagnosis.category.value}",
            f"failed_step={report.failed_step_id or '-'}",
            f"failed_tool={report.failed_tool_name or '-'}",
            f"reason={diagnosis.reason}",
            f"repair_hint={diagnosis.repair_hint}",
        ]
        if diagnosis.suggested_fields:
            parts.append(f"suggested_fields={', '.join(diagnosis.suggested_fields)}")
        if diagnosis.suggested_filters:
            parts.append(f"suggested_filters={'; '.join(diagnosis.suggested_filters)}")
        if report.errors:
            parts.append(f"errors={'; '.join(report.errors[:5])}")
        return " | ".join(parts)
    return "; ".join(execution_output.errors[:5])
