"""Shared enums and base models."""

from enum import Enum

from pydantic import BaseModel, ConfigDict


class StrictBaseModel(BaseModel):
    """Base model for workflow schemas.

    Extra fields are forbidden so schema drift is caught early while the project
    is still evolving.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class FileType(str, Enum):
    CSV = "csv"
    EXCEL = "excel"


class PhysicalType(str, Enum):
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    STRING = "string"
    DATETIME = "datetime"
    CATEGORY = "category"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class ColumnRole(str, Enum):
    ID = "id"
    TIME = "time"
    METRIC = "metric"
    DIMENSION = "dimension"
    TEXT = "text"
    FLAG = "flag"
    UNKNOWN = "unknown"


class QualitySeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RouteDecision(str, Enum):
    CONTINUE = "continue"
    CONTINUE_WITH_WARNINGS = "continue_with_warnings"
    NEEDS_CLEANING = "needs_cleaning"
    STOP = "stop"
    ERROR = "error"


class EvidenceType(str, Enum):
    DATASET_PROFILE = "dataset_profile"
    COLUMN_PROFILE = "column_profile"
    SEMANTIC_SCHEMA = "semantic_schema"
    QUALITY_ISSUE = "quality_issue"
    CAPABILITY = "capability"
    ANALYSIS_RESULT = "analysis_result"
    CHART = "chart"
    CLAIM_VALIDATION = "claim_validation"
