"""Configuration loading for LLM providers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ENV_PREFIX = "GRAPH_DATA_ANALYSIS_"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


@dataclass(slots=True)
class LLMConfig:
    """Provider-neutral LLM configuration."""

    provider: str = "none"
    model: str | None = None
    fallback_models: list[str] | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1000
    timeout_seconds: float = 30.0

    @property
    def enabled(self) -> bool:
        return self.provider not in {"", "none", "noop"} and bool(self.model)


def load_llm_config(env_file: str | Path | None = None) -> LLMConfig:
    """Load LLM settings from environment and an optional .env file.

    Values already present in the process environment take precedence over
    values read from the file.
    """

    file_values = _read_env_file(env_file or DEFAULT_ENV_FILE)
    return LLMConfig(
        provider=_get_value("LLM_PROVIDER", file_values, default="none"),
        model=_get_value("LLM_MODEL", file_values, default=None),
        fallback_models=_get_list("LLM_FALLBACK_MODELS", file_values),
        api_key=_get_value("LLM_API_KEY", file_values, default=None),
        base_url=_get_value("LLM_BASE_URL", file_values, default=None),
        temperature=_get_float("LLM_TEMPERATURE", file_values, default=0.0),
        max_tokens=_get_int("LLM_MAX_TOKENS", file_values, default=1000),
        timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", file_values, default=30.0),
    )


def _get_value(key: str, file_values: dict[str, str], *, default: str | None) -> str | None:
    full_key = f"{ENV_PREFIX}{key}"
    return os.getenv(full_key) or file_values.get(full_key) or default


def _get_int(key: str, file_values: dict[str, str], *, default: int) -> int:
    value = _get_value(key, file_values, default=str(default))
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


def _get_float(key: str, file_values: dict[str, str], *, default: float) -> float:
    value = _get_value(key, file_values, default=str(default))
    try:
        return float(value) if value is not None else default
    except ValueError:
        return default


def _get_list(key: str, file_values: dict[str, str]) -> list[str]:
    value = _get_value(key, file_values, default="")
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _read_env_file(env_file: str | Path) -> dict[str, str]:
    path = Path(env_file)
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = _strip_quotes(value.strip())
    return values


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
