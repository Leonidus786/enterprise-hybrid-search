"""Google Gemini adapter for the provider-neutral LLM contracts.

Install the optional SDK with ``uv sync --extra gemini``. The API key is read
from ``GEMINI_API_KEY`` unless explicitly supplied. The core LLM contracts do
not import or depend on the Google SDK.
"""
from __future__ import annotations

import importlib
import math
import os
from typing import Any

from .llm import (
    LLMAuthenticationError,
    LLMProviderResponseError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from .llm_transport import TRANSPORT_ERRORS, normalize_transport_error


def _load_gemini_sdk() -> tuple[Any, Any]:
    """Load the optional Google Gen AI SDK only when this adapter is used."""
    try:
        sdk = importlib.import_module("google.genai")
        errors = importlib.import_module("google.genai.errors")
    except ImportError as exc:
        raise ImportError(
            "Gemini support requires the optional dependency; run `uv sync --extra gemini`."
        ) from exc
    return sdk, errors


class GeminiLLMProvider:
    """Synchronous Google Gemini provider implementing ``LLMProvider``."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError("timeout must be a finite positive number")
        timeout = float(timeout)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")

        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        if client is None and (
            not isinstance(resolved_key, str) or not resolved_key.strip()
        ):
            raise ValueError("GEMINI_API_KEY must be set or api_key supplied")

        self.model = model.strip()
        self.timeout = timeout
        self._sdk, self._errors = _load_gemini_sdk()
        self.client = client
        if self.client is None:
            self.client = self._sdk.Client(
                api_key=resolved_key,
                http_options={
                    "timeout": int(timeout * 1000),
                    "retry_options": {"attempts": 1},
                },
            )

    @staticmethod
    def _render_request(request: LLMRequest) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")

        system_parts = [
            message.content
            for message in request.messages
            if message.role in ("system", "developer")
        ]
        contents = [
            {
                "role": "model" if message.role == "assistant" else "user",
                "parts": [{"text": message.content}],
            }
            for message in request.messages
            if message.role in ("user", "assistant")
        ]
        config: dict[str, Any] = {"temperature": request.temperature}
        if request.max_output_tokens is not None:
            config["max_output_tokens"] = request.max_output_tokens
        if system_parts:
            config["system_instruction"] = "\n\n".join(system_parts)
        return contents, config

    def count_input_tokens(self, request: LLMRequest) -> int:
        """Count all prompt text with the Gemini tokenizer before generation.

        The Developer API SDK cannot pass system_instruction in CountTokensConfig.
        Count that text as an additional user turn; the result is an estimate,
        not an exact guarantee of generation input usage.
        """
        contents, config = self._render_request(request)
        if "system_instruction" in config:
            contents = [{"role": "user", "parts": [{"text": config["system_instruction"]}]}] + contents
        try:
            response = self.client.models.count_tokens(model=self.model, contents=contents)
        except self._errors.APIError as exc:
            self._raise_provider_error(exc)
        except TRANSPORT_ERRORS as exc:
            raise normalize_transport_error(exc, operation="Gemini token count") from None
        count = getattr(response, "total_tokens", None)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise LLMProviderResponseError("Gemini returned an invalid input token count.")
        return count

    def complete(self, request: LLMRequest) -> LLMResponse:
        contents, config = self._render_request(request)
        try:
            raw_response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except self._errors.APIError as exc:
            self._raise_provider_error(exc)
        except TRANSPORT_ERRORS as exc:
            raise normalize_transport_error(exc, operation="Gemini generation") from None

        return self._normalize_response(raw_response)

    def _raise_provider_error(self, exc: Exception) -> None:
        raw_code = getattr(exc, "code", None)
        status_code = (
            raw_code
            if isinstance(raw_code, int) and not isinstance(raw_code, bool)
            else None
        )
        raw_status = getattr(exc, "status", None)
        error_code = raw_status if isinstance(raw_status, str) and raw_status.strip() else None
        raw_message = getattr(exc, "message", None)
        if not isinstance(raw_message, str) or not raw_message.strip():
            raw_message = str(exc)
        provider_message = raw_message.strip()[:1000] or None

        if status_code in (401, 403):
            raise LLMAuthenticationError(
                f"Gemini rejected credentials or project access (HTTP {status_code})."
            ) from exc
        if status_code == 429:
            headers = getattr(getattr(exc, "response", None), "headers", {})
            retry_after = None
            if hasattr(headers, "get"):
                raw_retry = headers.get("retry-after") or headers.get("Retry-After")
                try:
                    candidate = float(raw_retry)
                    if math.isfinite(candidate) and candidate >= 0:
                        retry_after = candidate
                except (TypeError, ValueError):
                    pass
            raise LLMRateLimitError(
                "Gemini rate limit reached.",
                retryable=retry_after is not None,
                retry_after_seconds=retry_after,
                error_code=error_code,
                provider_message=provider_message,
                status_code=status_code,
            ) from exc
        if status_code in (408, 504):
            raise LLMTimeoutError("Gemini request timed out.") from exc
        if status_code is not None and status_code >= 500:
            raise LLMProviderUnavailableError(
                f"Gemini is temporarily unavailable (HTTP {status_code})."
            ) from exc
        raise LLMProviderResponseError(
            f"Gemini rejected the request{f' with HTTP {status_code}' if status_code is not None else ''}.",
            status_code=status_code,
            error_code=error_code,
            provider_message=provider_message,
        ) from exc

    def _normalize_response(self, raw_response: Any) -> LLMResponse:
        try:
            text = raw_response.text
            if not isinstance(text, str) or not text.strip():
                raise ValueError("response text is missing or empty")

            raw_usage = getattr(raw_response, "usage_metadata", None)
            usage = None
            if raw_usage is not None:
                prompt_tokens = getattr(raw_usage, "prompt_token_count", None)
                candidate_tokens = getattr(raw_usage, "candidates_token_count", None)
                thoughts_tokens = getattr(raw_usage, "thoughts_token_count", 0)
                tool_use_prompt_tokens = getattr(raw_usage, "tool_use_prompt_token_count", 0)

                thoughts_tokens = 0 if thoughts_tokens is None else thoughts_tokens
                tool_use_prompt_tokens = 0 if tool_use_prompt_tokens is None else tool_use_prompt_tokens

                for name, value in (
                    ("candidates_token_count", candidate_tokens),
                    ("thoughts_token_count", thoughts_tokens),
                    ("tool_use_prompt_token_count", tool_use_prompt_tokens),
                ):
                    if value is not None and (
                        isinstance(value, bool) or not isinstance(value, int) or value < 0
                    ):
                        raise ValueError(f"{name} must be a non-negative integer or None")

                completion_tokens = (
                    None
                    if candidate_tokens is None and thoughts_tokens == 0
                    else (candidate_tokens or 0) + thoughts_tokens
                )
                total_tokens = getattr(raw_usage, "total_token_count", None)
                if tool_use_prompt_tokens > 0:
                    total_tokens = None

                usage = LLMUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )

            candidates = getattr(raw_response, "candidates", None) or []
            finish_reason = (
                getattr(candidates[0], "finish_reason", None) if candidates else None
            )
            if finish_reason is not None:
                finish_reason = getattr(finish_reason, "value", finish_reason)
                if not isinstance(finish_reason, str):
                    raise ValueError("finish reason must be a string")
                # Normalize provider-specific names to the shared RAG boundary.
                finish_reason = {"STOP": "stop", "MAX_TOKENS": "length"}.get(
                    finish_reason.upper(), finish_reason
                )
                if finish_reason not in ("stop", "length"):
                    raise ValueError("Gemini returned a non-success finish reason")
            model = getattr(raw_response, "model_version", None) or self.model
            request_id = getattr(raw_response, "response_id", None)
            return LLMResponse(
                text=text,
                model=model,
                finish_reason=finish_reason,
                usage=usage,
                request_id=request_id,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LLMProviderResponseError(
                "Gemini returned a malformed or incomplete completion response."
            ) from exc
