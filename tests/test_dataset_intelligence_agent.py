from pathlib import Path

from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent
from graph_data_analysis.schemas.common import RouteDecision
from graph_data_analysis.schemas.common import ColumnRole
from graph_data_analysis.schemas.dataset import ColumnSemanticHint


def test_dataset_intelligence_agent_runs_on_sample_csv() -> None:
    sample_path = Path(__file__).parents[1] / "test_data" / "anime_10yr_test_dataset.csv"

    result = DatasetIntelligenceAgent().run(str(sample_path))

    assert result.ingestion_report.success is True
    assert result.dataset_profile is not None
    assert result.dataset_profile.row_count == 50
    assert result.semantic_schema
    assert result.quality_report is not None
    assert result.capability_matrix is not None
    assert result.context_pack is not None
    assert result.initial_evidence
    assert result.route_decision in {
        RouteDecision.CONTINUE,
        RouteDecision.CONTINUE_WITH_WARNINGS,
        RouteDecision.NEEDS_CLEANING,
    }


def test_dataset_intelligence_agent_accepts_role_hint_provider() -> None:
    class FakeHintProvider:
        def infer_hints(self, columns, *, dataset_summary=None):
            return [
                ColumnSemanticHint(
                    name=column.name,
                    suggested_role=ColumnRole.DIMENSION,
                    confidence=0.9,
                    reason="semantic name suggests groupable entity",
                )
                for column in columns
                if column.name == "studio"
            ]

    sample_path = Path(__file__).parents[1] / "test_data" / "anime_10yr_test_dataset.csv"

    result = DatasetIntelligenceAgent(role_hint_provider=FakeHintProvider()).run(str(sample_path))

    assert any(hint.name == "studio" for hint in result.semantic_hints)
    studio = next(column for column in result.semantic_schema if column.name == "studio")
    assert studio.primary_role == ColumnRole.UNKNOWN
    assert studio.decided_by == "rules"
