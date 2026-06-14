from graph_data_analysis.analysis_executor import AnalysisExecutorAgent
from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent
from graph_data_analysis.report_writer import ReportWriterAgent
from graph_data_analysis.schemas.planning import (
    AnalysisPlan,
    AnalysisPlanStep,
    AnalysisType,
    PlannerStatus,
    PlanOperation,
    PlanValidationResult,
)
from graph_data_analysis.schemas.reporting import ReportStatus


def test_report_writer_creates_valid_evidence_backed_report(tmp_path) -> None:
    dataset_path = tmp_path / "sample.csv"
    dataset_path.write_text(
        "\n".join(
            [
                "rating_score,view_count,genre,release_date",
                "7.0,100,A,2024-01-01",
                "8.0,180,A,2024-02-01",
                "6.0,90,B,2024-03-01",
                "9.0,260,B,2024-04-01",
                "8.5,210,A,2024-05-01",
            ]
        ),
        encoding="utf-8",
    )
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))
    plan = AnalysisPlan(
        plan_id="plan_ds_test_001",
        analysis_goal="Check whether rating_score and view_count are related.",
        analysis_type=AnalysisType.RELATIONSHIP,
        selected_fields={"metrics": ["rating_score", "view_count"]},
        steps=[
            AnalysisPlanStep(
                step_id="step_001",
                operation=PlanOperation.CORRELATION,
                purpose="Measure the relationship between rating and views.",
                input_fields=["rating_score", "view_count"],
                metric_fields=["rating_score", "view_count"],
                method="pearson_and_spearman",
                expected_output="Correlation statistics.",
            ),
        ],
        validation=PlanValidationResult(is_valid=True, attempt=1),
        status=PlannerStatus.VALID,
    )
    executor_output = AnalysisExecutorAgent(prefer_langgraph=False).run(
        dataset_path=str(dataset_path),
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
    )
    evidence_ledger = [*dataset_output.initial_evidence, *executor_output.new_evidence]

    output = ReportWriterAgent(prefer_langgraph=False).run(
        user_question="Are rating and views related?",
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
        execution_output=executor_output,
        evidence_ledger=evidence_ledger,
    )

    assert output.status == ReportStatus.VALIDATED
    assert output.report is not None
    assert output.validation_result is not None
    assert output.validation_result.is_valid is True
    assert output.report.key_findings
    assert output.report.evidence_table
    assert output.report.key_findings[0].evidence_ids[0] in {
        evidence.evidence_id for evidence in evidence_ledger
    }
