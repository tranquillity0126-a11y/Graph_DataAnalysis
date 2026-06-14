from graph_data_analysis.schemas import (
    ColumnProfile,
    DatasetProfile,
    FileType,
    IngestionReport,
    PhysicalType,
    SourceInfo,
)


def test_dataset_profile_schema_round_trip() -> None:
    source = SourceInfo(
        dataset_id="ds_test",
        file_name="sample.csv",
        file_path="sample.csv",
        file_type=FileType.CSV,
    )
    ingestion = IngestionReport(
        success=True,
        row_count=2,
        column_count=1,
        original_columns=["amount"],
        normalized_columns=["amount"],
    )
    profile = DatasetProfile(
        row_count=2,
        column_count=1,
        columns=["amount"],
        column_profiles=[
            ColumnProfile(
                name="amount",
                original_name="amount",
                physical_type=PhysicalType.FLOAT,
                pandas_dtype="float64",
                missing_count=0,
                missing_rate=0.0,
                unique_count=2,
                unique_ratio=1.0,
                sample_values=[12.5, 13.5],
            )
        ],
    )

    assert source.file_type == FileType.CSV
    assert ingestion.success is True
    assert profile.column_profiles[0].name == "amount"
