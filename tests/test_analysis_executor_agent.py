from graph_data_analysis.analysis_executor import AnalysisExecutorAgent
from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent
from graph_data_analysis.schemas.execution import ExecutionStatus
from graph_data_analysis.schemas.execution import ExecutionFailureCategory
from graph_data_analysis.schemas.planning import (
    AnalysisPlan,
    AnalysisPlanStep,
    AnalysisType,
    PlannerStatus,
    PlanOperation,
    PlanValidationResult,
)


def test_analysis_executor_runs_correlation_plan(tmp_path) -> None:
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
                operation=PlanOperation.QUALITY_CHECK,
                purpose="Check selected fields before correlation.",
                input_fields=["rating_score", "view_count"],
                metric_fields=["rating_score", "view_count"],
                method="selected_field_quality_summary",
                expected_output="Quality summary.",
            ),
            AnalysisPlanStep(
                step_id="step_002",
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

    output = AnalysisExecutorAgent(prefer_langgraph=False).run(
        dataset_path=str(dataset_path),
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
    )

    assert output.status == ExecutionStatus.SUCCESS
    assert len(output.step_results) == 2
    assert len(output.new_evidence) == 2
    correlation_result = output.step_results[1].result
    assert correlation_result["pairs"][0]["sample_count"] == 5
    assert correlation_result["pairs"][0]["pearson"] > 0


def test_analysis_executor_outputs_grouped_year_time_series(tmp_path) -> None:
    dataset_path = tmp_path / "anime.csv"
    dataset_path.write_text(
        "\n".join(
            [
                "title,release_year,views_million",
                "Blade of Dawn,2021,32.4",
                "Blade of Dawn,2022,36.1",
                "Orbit Children,2021,27.9",
                "Orbit Children,2022,31.8",
            ]
        ),
        encoding="utf-8",
    )
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))
    plan = AnalysisPlan(
        plan_id="plan_ds_anime_001",
        analysis_goal="我想看看各个动漫随着年份的播放量折线图",
        analysis_type=AnalysisType.TIME_TREND,
        selected_fields={
            "metrics": ["views_million"],
            "dimensions": ["title"],
            "time_fields": ["release_year"],
        },
        steps=[
            AnalysisPlanStep(
                step_id="step_001",
                operation=PlanOperation.TIME_SERIES,
                purpose="Analyze views over time by anime title.",
                input_fields=["views_million", "release_year", "title"],
                metric_fields=["views_million"],
                dimension_fields=["title"],
                time_fields=["release_year"],
                method="time_bucket_aggregation_by_dimension",
                expected_output="Grouped time trend table.",
            ),
        ],
        validation=PlanValidationResult(is_valid=True, attempt=1),
        status=PlannerStatus.VALID,
    )

    output = AnalysisExecutorAgent(prefer_langgraph=False).run(
        dataset_path=str(dataset_path),
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
    )

    assert output.status == ExecutionStatus.SUCCESS
    result = output.step_results[0].result
    assert result["frequency"] == "year"
    assert [row["time_bucket"] for row in result["buckets"]] == ["2021", "2022"]
    assert result["dimension_field"] == "title"
    assert len(result["series"]) == 4
    assert result["series"][0]["dimension_value"] == "Blade of Dawn"


def test_analysis_executor_runs_filter_aggregation_and_histogram_tools(tmp_path) -> None:
    dataset_path = tmp_path / "tools.csv"
    dataset_path.write_text(
        "\n".join(
            [
                "title,genre,views_million",
                "A,ACTION,10",
                "B,ACTION,20",
                "C,DRAMA,30",
                "D,DRAMA,40",
            ]
        ),
        encoding="utf-8",
    )
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))
    plan = AnalysisPlan(
        plan_id="plan_ds_tools_001",
        analysis_goal="Run tool coverage.",
        analysis_type=AnalysisType.OVERVIEW,
        selected_fields={"metrics": ["views_million"], "dimensions": ["genre"]},
        steps=[
            AnalysisPlanStep(
                step_id="step_001",
                tool_name="filter_records",
                operation=PlanOperation.FILTER,
                purpose="Filter one record.",
                input_fields=["title", "genre", "views_million"],
                filters=[{"field": "title", "operator": "contains", "value": "A"}],
                method="filtered_records",
                expected_output="Filtered records.",
            ),
            AnalysisPlanStep(
                step_id="step_002",
                tool_name="aggregation_table",
                operation=PlanOperation.AGGREGATION,
                purpose="Aggregate views by genre.",
                input_fields=["genre", "views_million"],
                metric_fields=["views_million"],
                dimension_fields=["genre"],
                parameters={"aggregation": "sum"},
                method="aggregation_table",
                expected_output="Aggregation table.",
            ),
            AnalysisPlanStep(
                step_id="step_003",
                tool_name="histogram_chart",
                operation=PlanOperation.CHART,
                purpose="Create histogram data.",
                input_fields=["views_million"],
                metric_fields=["views_million"],
                chart_type="histogram",
                method="histogram_chart",
                expected_output="Histogram bins.",
            ),
        ],
        validation=PlanValidationResult(is_valid=True, attempt=1),
        status=PlannerStatus.VALID,
    )

    output = AnalysisExecutorAgent(prefer_langgraph=False).run(
        dataset_path=str(dataset_path),
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
    )

    assert output.status == ExecutionStatus.SUCCESS
    assert output.step_results[0].result["rows"][0]["title"] == "A"
    assert output.step_results[1].result["rows"]
    assert output.step_results[2].result["chart_type"] == "histogram"
    assert output.step_results[2].result["bins"]


def test_analysis_executor_attaches_failure_report_for_missing_field(tmp_path) -> None:
    dataset_path = tmp_path / "failure.csv"
    dataset_path.write_text("title,views_million\nA,10\n", encoding="utf-8")
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))
    plan = AnalysisPlan(
        plan_id="plan_ds_failure_001",
        analysis_goal="Force missing field failure.",
        analysis_type=AnalysisType.RANKING,
        selected_fields={"metrics": ["missing_metric"]},
        steps=[
            AnalysisPlanStep(
                step_id="step_001",
                tool_name="ranking",
                operation=PlanOperation.RANKING,
                purpose="Rank by a missing metric.",
                input_fields=["missing_metric"],
                metric_fields=["missing_metric"],
                method="top_bottom_ranking",
                expected_output="Ranking table.",
            ),
        ],
        validation=PlanValidationResult(is_valid=True, attempt=1),
        status=PlannerStatus.VALID,
    )

    output = AnalysisExecutorAgent(prefer_langgraph=False).run(
        dataset_path=str(dataset_path),
        dataset_intelligence=dataset_output,
        analysis_plan=plan,
    )

    assert output.status == ExecutionStatus.FAILED
    assert output.failure_report is not None
    assert output.failure_report.diagnosis.category == ExecutionFailureCategory.FIELD_NOT_FOUND
    assert output.failure_report.diagnosis.retryable is True
