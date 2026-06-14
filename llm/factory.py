"""Factories for LLM clients and LLM-backed agent helpers."""

from __future__ import annotations

from graph_data_analysis.dataset_intelligence.role_hints import (
    NoopColumnSemanticHintProvider,
    PromptedColumnSemanticHintProvider,
)
from llm.config import LLMConfig, load_llm_config
from llm.openai_compatible import OpenAICompatibleChatModel
from llm.prompts import load_prompt_template


def create_chat_model(config: LLMConfig | None = None):
    """Create a chat model from config.

    Returns ``None`` when the provider is disabled, letting callers safely fall
    back to deterministic behavior.
    """

    resolved = config or load_llm_config()
    if not resolved.enabled:
        return None
    if resolved.provider == "openai_compatible":
        return OpenAICompatibleChatModel(resolved)
    raise ValueError(f"Unsupported LLM provider: {resolved.provider}")


def create_role_hint_provider(config: LLMConfig | None = None):
    """Create the role-hint provider used by DatasetIntelligenceAgent."""

    model = create_chat_model(config)
    if model is None:
        return NoopColumnSemanticHintProvider()
    prompt_template = load_prompt_template("column_role_hints.md")
    return PromptedColumnSemanticHintProvider(model, prompt_template=prompt_template)
