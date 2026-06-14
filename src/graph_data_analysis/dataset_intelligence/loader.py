"""File loading for CSV and Excel datasets."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from graph_data_analysis.dataset_intelligence.types import LoadedDataset
from graph_data_analysis.dataset_intelligence.utils import deduplicate_names, file_sha1, make_dataset_id
from graph_data_analysis.schemas.common import FileType
from graph_data_analysis.schemas.dataset import IngestionReport, SourceInfo


class FileLoader:
    """Load CSV or Excel files into a normalized DataFrame."""

    CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "latin1")
    EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}

    def load(
        self,
        dataset_path: str,
        *,
        dataset_id: str | None = None,
        sheet_name: str | None = None,
    ) -> LoadedDataset:
        path = Path(dataset_path)
        resolved_dataset_id = dataset_id or make_dataset_id(path)
        file_type = self._detect_file_type(path)
        source_info = SourceInfo(
            dataset_id=resolved_dataset_id,
            file_name=path.name,
            file_path=str(path.resolve()) if path.exists() else str(path),
            file_type=file_type,
            sheet_name=sheet_name,
            file_size_bytes=path.stat().st_size if path.exists() else None,
            file_hash=file_sha1(path),
        )

        if not path.exists():
            report = IngestionReport(success=False, errors=[f"File does not exist: {path}"])
            return LoadedDataset(pd.DataFrame(), source_info, report, {})

        if file_type == FileType.CSV:
            dataframe, report = self._read_csv(path)
        else:
            dataframe, report = self._read_excel(path, sheet_name=sheet_name)

        original_columns = [str(column) for column in dataframe.columns]
        normalized_columns = deduplicate_names(original_columns)
        original_to_normalized = dict(zip(original_columns, normalized_columns, strict=False))
        dataframe = dataframe.copy()
        dataframe.columns = normalized_columns

        report.original_columns = original_columns
        report.normalized_columns = normalized_columns
        report.row_count = int(dataframe.shape[0])
        report.column_count = int(dataframe.shape[1])
        if dataframe.empty:
            report.warnings.append("Dataset is empty after loading.")
        if len(set(original_columns)) != len(original_columns):
            report.warnings.append("Original dataset contains duplicate column names.")
        if original_columns != normalized_columns:
            report.warnings.append("Column names were normalized for internal use.")

        return LoadedDataset(dataframe, source_info, report, original_to_normalized)

    def _detect_file_type(self, path: Path) -> FileType:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return FileType.CSV
        if suffix in self.EXCEL_SUFFIXES:
            return FileType.EXCEL
        raise ValueError(f"Unsupported file type: {suffix}. Only CSV and Excel are supported.")

    def _read_csv(self, path: Path) -> tuple[pd.DataFrame, IngestionReport]:
        errors: list[str] = []
        for encoding in self.CSV_ENCODINGS:
            try:
                delimiter = self._sniff_delimiter(path, encoding)
                dataframe = pd.read_csv(path, encoding=encoding, sep=delimiter)
                return dataframe, IngestionReport(
                    success=True,
                    encoding=encoding,
                    delimiter=delimiter,
                    warnings=[],
                    errors=[],
                )
            except UnicodeDecodeError as exc:
                errors.append(f"{encoding}: {exc}")
            except Exception as exc:  # pragma: no cover - error text depends on parser internals
                errors.append(f"{encoding}: {exc}")
        return pd.DataFrame(), IngestionReport(
            success=False,
            errors=["Failed to read CSV with supported encodings.", *errors],
        )

    def _sniff_delimiter(self, path: Path, encoding: str) -> str:
        with path.open("r", encoding=encoding, newline="") as handle:
            sample = handle.read(4096)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            return dialect.delimiter
        except csv.Error:
            return ","

    def _read_excel(self, path: Path, *, sheet_name: str | None) -> tuple[pd.DataFrame, IngestionReport]:
        try:
            dataframe = pd.read_excel(path, sheet_name=sheet_name or 0)
            return dataframe, IngestionReport(success=True)
        except Exception as exc:  # pragma: no cover - depends on local Excel engines
            return pd.DataFrame(), IngestionReport(success=False, errors=[str(exc)])
