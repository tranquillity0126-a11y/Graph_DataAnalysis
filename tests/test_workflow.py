from pathlib import Path

from graph_data_analysis.graph.workflow import DataAnalysisWorkflow
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput, ExecutionStatus
from graph_data_analysis.schemas.reporting import (
    EvidenceBackedReport,
    ReportStatus,
    ReportValidationResult,
    ReportWriterOutput,
)
from graph_data_analysis.schemas.workflow import WorkflowStatus


SAMPLE_PATH = Path(__file__).parents[1] / "test_data" / "anime_10yr_test_dataset.csv"


def test_workflow_runs_through_report_on_sample_csv_without_llm() -> None:
    output = DataAnalysisWorkflow(prefer_langgraph=False).run(
        dataset_path=str(SAMPLE_PATH),
        user_question="\u8bc4\u5206\u548c\u64ad\u653e\u91cf\u6709\u6ca1\u6709\u5173\u7cfb\uff1f",
    )

    assert output.status == WorkflowStatus.REPORTED
    assert output.dataset_intelligence is not None
    assert output.dataset_intelligence.dataset_profile is not None
    assert output.planner_output is not None
    assert output.planner_output.plan is not None
    assert output.planner_output.validation_result is not None
    assert output.planner_output.validation_result.is_valid is True
    assert output.executor_output is not None
    assert output.executor_output.step_results
    assert output.report_output is not None
    assert output.report_output.report is not None
    assert output.report_output.validation_result is not None
    assert output.report_output.validation_result.is_valid is True
    assert output.evidence_ledger


def test_workflow_supports_chinese_relationship_question_without_llm() -> None:
    question = "\u8bc4\u5206\u548c\u64ad\u653e\u91cf\u6709\u6ca1\u6709\u5173\u7cfb\uff1f"

    output = DataAnalysisWorkflow(prefer_langgraph=False).run(
        dataset_path=str(SAMPLE_PATH),
        user_question=question,
    )

    assert output.status == WorkflowStatus.REPORTED
    assert output.planner_output is not None
    assert output.planner_output.plan is not None
    assert output.planner_output.plan.analysis_type.value == "relationship_analysis"
    assert output.planner_output.plan.selected_fields["metrics"] == [
        "viewer_rating_10",
        "total_views_million",
    ]


def test_workflow_supports_filtered_bar_chart_question_without_llm() -> None:
    question = "\u6211\u770b\u4e00\u4e0b\u5492\u672f\u56de\u6218\u7684\u64ad\u653e\u91cf\u7684\u67f1\u72b6\u56fe"

    output = DataAnalysisWorkflow(prefer_langgraph=False).run(
        dataset_path=str(SAMPLE_PATH),
        user_question=question,
    )

    assert output.status == WorkflowStatus.REPORTED
    assert output.planner_output is not None
    assert output.planner_output.plan is not None
    chart_step = output.planner_output.plan.steps[-1]
    assert chart_step.operation.value == "chart"
    assert chart_step.filters[0].field == "title_cn"
    assert chart_step.filters[0].value == "\u5492\u672f\u56de\u6218"
    assert output.executor_output is not None
    chart_result = output.executor_output.step_results[-1].result
    assert chart_result["chart_type"] == "bar"
    assert chart_result["rows"] == [
        {
            "label": "\u5492\u672f\u56de\u6218",
            "total_views_million": 850.4,
            "mean": 850.4,
            "row_count": 1,
        }
    ]


def test_workflow_supports_top10_view_bar_chart_without_llm() -> None:
    question = "\u64ad\u653e\u91cf\u6392\u540d\u524d10\u7684\u67f1\u72b6\u56fe"

    output = DataAnalysisWorkflow(prefer_langgraph=False).run(
        dataset_path=str(SAMPLE_PATH),
        user_question=question,
    )

    assert output.status == WorkflowStatus.REPORTED
    assert output.planner_output is not None
    assert output.planner_output.plan is not None
    chart_step = output.planner_output.plan.steps[-1]
    assert chart_step.operation.value == "chart"
    assert chart_step.metric_fields == ["total_views_million"]
    assert chart_step.dimension_fields == ["title_cn"]
    assert chart_step.limit == 10
    assert chart_step.sort_order == "desc"

    assert output.executor_output is not None
    chart_result = output.executor_output.step_results[-1].result
    rows = chart_result["rows"]
    values = [row["total_views_million"] for row in rows]
    assert len(rows) == 10
    assert chart_result["limit"] == 10
    assert chart_result["sort_order"] == "desc"
    assert values == sorted(values, reverse=True)


def test_langgraph_replans_once_after_executor_failure() -> None:
    class FailingThenSuccessfulExecutor:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, *, analysis_plan, **kwargs) -> AnalysisExecutionOutput:
            del kwargs
            self.calls += 1
            if self.calls == 1:
                return AnalysisExecutionOutput(
                    execution_id="exec_failed",
                    plan_id=analysis_plan.plan_id,
                    status=ExecutionStatus.FAILED,
                    errors=["forced executor failure"],
                )
            return AnalysisExecutionOutput(
                execution_id="exec_success",
                plan_id=analysis_plan.plan_id,
                status=ExecutionStatus.SUCCESS,
            )

    class StubReportAgent:
        def run(self, *, user_question, **kwargs) -> ReportWriterOutput:
            del kwargs
            report = EvidenceBackedReport(
                report_id="report_replan_test",
                title="回转测试报告",
                user_question=user_question,
                executive_summary="执行失败后成功回到计划器并完成报告。",
                markdown="# 回转测试报告",
            )
            return ReportWriterOutput(
                report=report,
                validation_result=ReportValidationResult(is_valid=True, attempt=1),
                attempts=1,
                status=ReportStatus.VALIDATED,
            )

    executor = FailingThenSuccessfulExecutor()
    output = DataAnalysisWorkflow(
        executor_agent=executor,
        report_agent=StubReportAgent(),
        prefer_langgraph=True,
    ).run(
        dataset_path=str(SAMPLE_PATH),
        user_question="\u8bc4\u5206\u548c\u64ad\u653e\u91cf\u6709\u6ca1\u6709\u5173\u7cfb\uff1f",
    )

    assert output.status == WorkflowStatus.REPORTED
    assert executor.calls == 2
    assert output.report_output is not None
    assert output.report_output.status == ReportStatus.VALIDATED
