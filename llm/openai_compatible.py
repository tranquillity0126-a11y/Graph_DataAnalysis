"""Minimal OpenAI-compatible chat client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import requests

from llm.config import LLMConfig


@dataclass(slots=True)
class ChatResponse:
    """Small response object compatible with ``response.content`` access."""

    content: str
    raw: dict[str, Any]


class OpenAICompatibleChatModel:
    """Chat model wrapper for OpenAI-compatible /chat/completions APIs."""

    def __init__(self, config: LLMConfig) -> None:
        if not config.model:
            raise ValueError("LLM model is required.")
        if not config.base_url:
            raise ValueError("LLM base_url is required for openai_compatible provider.")
        if not config.api_key:
            raise ValueError("LLM api_key is required for openai_compatible provider.")
        self.config = config

    def invoke(self, prompt: str) -> ChatResponse:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        last_error: RuntimeError | None = None
        for model in self._candidate_models():
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            }
            try:
                response = requests.post(
                    self._chat_completions_url(),
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=self.config.timeout_seconds,
                )
                if not response.ok:
                    error = RuntimeError(f"LLM HTTP error {response.status_code} for model {model}: {response.text}")
                    if self._should_try_next_model(response.status_code):
                        last_error = error
                        continue
                    raise error
                raw = response.json()
                content = self._extract_content(raw)
                return ChatResponse(content=content, raw=raw)
            except requests.exceptions.SSLError as exc:
                raise RuntimeError(f"LLM SSL error: {exc}") from exc
            except requests.exceptions.RequestException as exc:
                raise RuntimeError(f"LLM connection error: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"LLM returned invalid JSON: {exc}") from exc
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    last_error = exc
                    continue
                raise RuntimeError(f"LLM request failed: {type(exc).__name__}: {exc}") from exc
        if last_error is not None:
            raise last_error
        raise RuntimeError("LLM request failed: no candidate model available.")

    def _candidate_models(self) -> list[str]:
        models = [self.config.model, *(self.config.fallback_models or [])]
        return [model for index, model in enumerate(models) if model and model not in models[:index]]

    def _should_try_next_model(self, status_code: int) -> bool:
        return status_code in {400, 402, 403, 429}

    def _chat_completions_url(self) -> str:
        return self.config.base_url.rstrip("/") + "/chat/completions"

    def _extract_content(self, raw: dict[str, Any]) -> str:
        choices = raw.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        return ""
