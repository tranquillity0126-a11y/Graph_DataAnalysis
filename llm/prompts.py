"""Prompt template loading from the project-level llm directory."""

from __future__ import annotations

from pathlib import Path


PROMPT_DIR = Path(__file__).parent / "prompts"


def load_prompt_template(name: str) -> str:
    """Load a Markdown prompt template from llm/prompts."""

    path = PROMPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")
