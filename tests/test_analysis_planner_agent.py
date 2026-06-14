from graph_data_analysis.analysis_planner import AnalysisPlannerAgent
from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent
from graph_data_analysis.schemas.common import EvidenceType, FileType, PhysicalType, QualitySeverity
from graph_data_analysis.schemas.dataset import (
    AnalysisConstraints,
    CapabilityMatrix,
    ColumnCapabilities,
    ColumnProfile,
    ContextPack,
    DatasetIntelligenceOutput,
    DatasetProfile,
    IngestionReport,
    NumericStats,
    QualityIssue,
    QualityReport,
    SourceInfo,
)
from graph_data_analysis.schemas.planning import AnalysisType, PlannerStatus, PlanOperation
from graph_data_analysis.schemas.planning import IntentFieldSelection
from graph_data_analysis.analysis_planner.providers import HeuristicPlanGenerationProvider


def build_dataset_intelligence_fixture() -> DatasetIntelligenceOutput:
    source = SourceInfo(
        dataset_id="ds_test",
        file_name="sample.csv",
        file_path="sample.csv",
        file_type=FileType.CSV,
    )
    profile = DatasetProfile(
        row_count=100,
        column_count=4,
        columns=["rating_score", "view_count", "genre", "release_date"],
        column_profiles=[
            ColumnProfile(
                name="rating_score",
                original_name="rating_score",
                physical_type=PhysicalType.FLOAT,
                pandas_dtype="float64",
                missing_count=0,
                missing_rate=0,
                unique_count=30,
                unique_ratio=0.3,
                numeric_stats=NumericStats(minimum=1, maximum=10, mean=7.5),
            ),
            ColumnProfile(
                name="view_count",
                original_name="view_count",
                physical_type=PhysicalType.INTEGER,
                pandas_dtype="int64",
                missing_count=0,
                missing_rate=0,
                unique_count=90,
                unique_ratio=0.9,
                numeric_stats=NumericStats(minimum=10, maximum=10000, mean=1200),
            ),
        ],
    )
    quality_issue = QualityIssue(
        issue_id="q_001",
        issue_type="high_outlier_rate",
        severity=QualitySeverity.MEDIUM,
        column="view_count",
        evidence="view_count has a high outlier rate.",
        metric_value=0.08,
        threshold=0.05,
        recommended_action="Use robust interpretation.",
    )
    quality_report = QualityReport(
        overall_score=88,
        issues=[quality_issue],
        summary=["high_outlier_rate: 1"],
        needs_cleaning=False,
        severe_issue_count=0,
    )
    capability_matrix = CapabilityMatrix(
        columns={
            "rating_score": ColumnCapabilities(
                column="rating_score",
                can_aggregate=True,
                can_rank=True,
                can_correlate=True,
                can_plot_histogram=True,
            ),
            "view_count": ColumnCapabilities(
                column="view_count",
                can_aggregate=True,
                can_rank=True,
                can_correlate=True,
                can_plot_histogram=True,
            ),
            "genre": ColumnCapabilities(
                column="genre",
                can_group_by=True,
                can_plot_bar=True,
            ),
            "release_date": ColumnCapabilities(
                column="release_date",
                can_group_by=True,
                can_time_series=True,
                can_plot_line=True,
            ),
        },
        dataset_capabilities={
            "can_compare_groups": True,
            "can_time_series": True,
            "can_correlate_metrics": True,
        },
        recommended_metrics=["rating_score", "view_count"],
        recommended_dimensions=["genre"],
        time_columns=["release_date"],
    )
    constraints = AnalysisConstraints(
        allowed_metrics=["rating_score", "view_count"],
        allowed_dimensions=["genre"],
        allowed_time_columns=["release_date"],
        warnings=["view_count has a high outlier rate."],
    )
    context_pack = ContextPack(
        dataset_summary="100 rows and 4 columns.",
        analysis_ready_fields={
            "metrics": ["rating_score", "view_count"],
            "dimensions": ["genre"],
            "time_columns": ["release_date"],
        },
        quality_summary=["high_outlier_rate: 1"],
    )
    return DatasetIntelligenceOutput(
        dataset_id="ds_test",
        source_info=source,
        ingestion_report=IngestionReport(success=True, row_count=100, column_count=4),
        dataset_profile=profile,
        quality_report=quality_report,
        capability_matrix=capability_matrix,
        analysis_constraints=constraints,
        context_pack=context_pack,
        initial_evidence=[],
    )


def test_analysis_planner_creates_valid_relationship_plan() -> None:
    output = AnalysisPlannerAgent(prefer_langgraph=False).run(
        user_question="评分和播放量有没有关系？",
        dataset_intelligence=build_dataset_intelligence_fixture(),
    )

    assert output.status == PlannerStatus.VALID
    assert output.plan is not None
    assert output.plan.analysis_type == AnalysisType.RELATIONSHIP
    assert any(step.operation == PlanOperation.CORRELATION for step in output.plan.steps)
    assert output.validation_result is not None
    assert output.validation_result.is_valid is True
    assert output.plan.validation.is_valid is True


def test_analysis_planner_supports_chinese_relationship_question() -> None:
    output = AnalysisPlannerAgent(prefer_langgraph=False).run(
        user_question="评分和播放量有没有关系？",
        dataset_intelligence=build_dataset_intelligence_fixture(),
    )

    assert output.status == PlannerStatus.VALID
    assert output.plan is not None
    assert output.plan.analysis_type == AnalysisType.RELATIONSHIP
    assert output.plan.selected_fields["metrics"] == ["rating_score", "view_count"]


def test_analysis_planner_selects_display_dimension_for_anime_time_chart(tmp_path) -> None:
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

    output = AnalysisPlannerAgent(prefer_langgraph=False).run(
        user_question="我想看看各个动漫随着年份的播放量折线图",
        dataset_intelligence=dataset_output,
    )

    assert output.status == PlannerStatus.VALID
    assert output.plan is not None
    assert output.plan.analysis_type == AnalysisType.TIME_TREND
    step = output.plan.steps[0]
    assert step.operation == PlanOperation.TIME_SERIES
    assert step.metric_fields == ["views_million"]
    assert step.time_fields == ["release_year"]
    assert step.dimension_fields == ["title"]


def test_analysis_planner_creates_filtered_bar_chart_plan_without_llm(tmp_path) -> None:
    dataset_path = tmp_path / "anime.csv"
    dataset_path.write_text(
        "\n".join(
            [
                "title_cn,total_views_million,release_year",
                "咒术回战,850.4,2020",
                "鬼灭之刃,920.0,2021",
            ]
        ),
        encoding="utf-8",
    )
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))

    output = AnalysisPlannerAgent(prefer_langgraph=False).run(
        user_question="我看一下咒术回战的播放量的柱状图",
        dataset_intelligence=dataset_output,
    )

    assert output.status == PlannerStatus.VALID
    assert output.plan is not None
    assert output.plan.analysis_type == AnalysisType.VISUALIZATION
    chart_step = output.plan.steps[-1]
    assert chart_step.operation == PlanOperation.CHART
    assert chart_step.metric_fields == ["total_views_million"]
    assert chart_step.dimension_fields == ["title_cn"]
    assert chart_step.chart_type == "bar"
    assert chart_step.filters[0].field == "title_cn"
    assert chart_step.filters[0].value == "咒术回战"


def test_analysis_planner_can_use_llm_provider_for_chart_plan(tmp_path) -> None:
    class FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, prompt: str):
            self.calls += 1
            if "Intent & Field Selection" in prompt:
                content = """
                {
                  "analysis_goal": "我看一下咒术回战的播放量的柱状图",
                  "analysis_type": "visualization",
                  "user_intent_summary": "用户想查看咒术回战播放量柱状图",
                  "primary_metrics": ["total_views_million"],
                  "secondary_metrics": [],
                  "dimensions": ["title_cn"],
                  "time_fields": [],
                  "filters": ["title_cn contains 咒术回战"],
                  "quality_risks": [],
                  "reasoning": "用户明确提到播放量、柱状图和动漫标题。"
                }
                """
            else:
                content = """
                {
                  "analysis_goal": "我看一下咒术回战的播放量的柱状图",
                  "analysis_type": "visualization",
                  "steps": [
                    {
                      "step_id": "step_001",
                      "operation": "chart",
                      "purpose": "生成咒术回战播放量柱状图数据",
                      "input_fields": ["title_cn", "total_views_million"],
                      "metric_fields": ["total_views_million"],
                      "dimension_fields": ["title_cn"],
                      "time_fields": [],
                      "filters": [{"field": "title_cn", "operator": "contains", "value": "咒术回战"}],
                      "chart_type": "bar",
                      "method": "bar_chart_data",
                      "quality_handling": "无",
                      "expected_output": "柱状图数据",
                      "expected_evidence_type": "chart"
                    }
                  ],
                  "assumptions": [],
                  "quality_notes": [],
                  "fallback_strategy": "如果无法画图，返回筛选后的表格。"
                }
                """

            class Response:
                pass

            response = Response()
            response.content = content
            return response

    dataset_path = tmp_path / "anime.csv"
    dataset_path.write_text(
        "\n".join(
            [
                "title_cn,total_views_million",
                "咒术回战,850.4",
                "鬼灭之刃,920.0",
            ]
        ),
        encoding="utf-8",
    )
    dataset_output = DatasetIntelligenceAgent().run(str(dataset_path))
    fake_llm = FakeLLM()
    agent = AnalysisPlannerAgent.from_llm(fake_llm)
    agent.prefer_langgraph = False

    output = agent.run(
        user_question="我看一下咒术回战的播放量的柱状图",
        dataset_intelligence=dataset_output,
    )

    assert fake_llm.calls >= 2
    assert output.status == PlannerStatus.VALID
    assert output.plan is not None
    assert output.plan.steps[0].operation == PlanOperation.CHART
    assert output.plan.steps[0].filters[0].value == "咒术回战"


def test_heuristic_fallback_keeps_topn_bar_chart_for_ranking_intent() -> None:
    intent = IntentFieldSelection(
        analysis_goal="播放量排名前10的柱状图",
        analysis_type=AnalysisType.RANKING,
        operation_hint="topn_bar_chart",
        user_intent_summary="用户要播放量前10柱状图。",
        primary_metrics=["view_count"],
        label_fields=["genre"],
        chart_type="bar",
        limit=10,
        sort_order="desc",
    )

    draft = HeuristicPlanGenerationProvider().generate(
        intent,
        build_dataset_intelligence_fixture(),
    )

    assert draft.steps[-1].tool_name == "topn_bar_chart"
    assert draft.steps[-1].operation == PlanOperation.CHART
