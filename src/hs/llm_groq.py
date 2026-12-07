"""Groq chat-completion adapter for the provider-neutral LLM contracts.

Install the optional SDK with ``uv sync --extra groq``. The API key is read
from ``GROQ_API_KEY`` unless explicitly supplied. No key is read or stored by
the provider-neutral ``hs.llm`` module.
"""
from __future__ import annotations

import importlib
import math
import os
import re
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


def _parse_retry_delay(value: object) -> float | None:
    """Parse numeric seconds or compact durations such as 5s and 1m30s."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None

    text = str(value).strip().lower()
    if not text:
        return None
    try:
        result = float(text)
    except ValueError:
        result = None
    if result is not None:
        return result if math.isfinite(result) and result >= 0 else None

    parts = list(re.finditer(r"(\d+(?:\.\d+)?)(ms|s|m|h)", text))
    if not parts or "".join(part.group(0) for part in parts) != text:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    seconds = sum(float(part.group(1)) * scale[part.group(2)] for part in parts)
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _rate_limit_metadata(exc: Exception) -> dict[str, Any]:
    """Extract safe retry metadata from a Groq SDK 429 exception."""
    body = getattr(exc, "body", None)
    error_body = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error_body, dict):
        error_body = {}

    provider_message = error_body.get("message")
    if not isinstance(provider_message, str):
        provider_message = None
    error_code = error_body.get("code") or error_body.get("type")
    if not isinstance(error_code, str):
        error_code = None

    response = getattr(exc, "response", None)
    raw_headers = getattr(response, "headers", {})
    headers = {
        str(key).lower(): value
        for key, value in raw_headers.items()
    } if hasattr(raw_headers, "items") else {}

    retry_after = _parse_retry_delay(headers.get("retry-after"))
    if retry_after is None:
        reset_delays = [
            delay
            for name in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
            if (delay := _parse_retry_delay(headers.get(name))) is not None
        ]
        retry_after = min(reset_delays) if reset_delays else None
    if retry_after is None and provider_message:
        body_delay = re.search(
            r"\bplease\s+try\s+again\s+in\s+(\d+(?:\.\d+)?(?:ms|s|m|h))\b",
            provider_message,
            flags=re.IGNORECASE,
        )
        if body_delay is not None:
            retry_after = _parse_retry_delay(body_delay.group(1))

    normalized_code = error_code.lower() if error_code else ""
    normalized_message = provider_message.lower() if provider_message else ""
    permanent_quota = (
        normalized_code in {
            "insufficient_quota",
            "quota_exceeded",
            "billing_hard_limit",
            "payment_required",
        }
        or any(
            phrase in normalized_message
            for phrase in (
                "you exceeded your current quota",
                "insufficient quota",
                "billing limit has been reached",
                "payment required",
            )
        )
    )
    status_code = getattr(exc, "status_code", 429)
    recognized_rate_limit = (
        normalized_code == "rate_limit_exceeded"
        or "rate limit reached" in normalized_message
    )
    retryable = (
        status_code == 429
        and recognized_rate_limit
        and not permanent_quota
        and retry_after is not None
        and retry_after <= 60.0
    )
    return {
        "retryable": retryable,
        "retry_after_seconds": retry_after,
        "error_code": error_code,
        "provider_message": provider_message,
        "status_code": status_code,
    }


def _load_groq_sdk() -> Any:
    """Import the optional SDK only when a Groq adapter is constructed."""
    try:
        return importlib.import_module("groq")
    except ImportError as exc:
        raise ImportError(
            "Groq support requires the optional 'groq' dependency; "
            "install it with `uv sync --extra groq`."
        ) from exc


class GroqLLMProvider:
    """Synchronous Groq implementation of the :class:`LLMProvider` contract.

    ``model`` must be supplied explicitly so the application, rather than the
    adapter, owns model selection and can change it without editing this code.
    SDK retries default to zero here: one ``complete`` call makes one SDK
    attempt, leaving retry policy to a higher orchestration layer.

    Groq's current chat-completion message schema does not expose a separate
    ``developer`` role. Provider-neutral developer messages are therefore
    translated to ``system`` messages, preserving message order.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 0,
        client: Any | None = None,
    ) -> None:
        if not isinstance(model, str):
            raise TypeError("model must be a non-empty string")
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError("timeout must be a finite positive number")
        timeout = float(timeout)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError("max_retries must be a non-negative integer")
        if max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if api_key is not None and (
            not isinstance(api_key, str) or not api_key.strip()
        ):
            raise ValueError("api_key must be a non-empty string or None")

        self.model = model.strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self._sdk = _load_groq_sdk()

        if client is None:
            resolved_api_key = api_key or os.getenv("GROQ_API_KEY")
            if not resolved_api_key or not resolved_api_key.strip():
                raise ValueError(
                    "Groq API key is required: pass api_key or set GROQ_API_KEY."
                )
            self._client = self._sdk.Groq(
                api_key=resolved_api_key,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        else:
            self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Create one Groq completion and normalize it to ``LLMResponse``."""
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")

        messages = [
            {
                "role": "system" if message.role == "developer" else message.role,
                "content": message.content,
            }
            for message in request.messages
        ]
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.max_output_tokens is not None:
            params["max_completion_tokens"] = request.max_output_tokens

        try:
            raw_response = self._client.chat.completions.create(**params)
        except self._sdk.APITimeoutError as exc:
            raise LLMTimeoutError("Groq request timed out.") from exc
        except self._sdk.RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq rate or quota limit was reached.",
                **_rate_limit_metadata(exc),
            ) from exc
        except self._sdk.APIConnectionError as exc:
            raise LLMProviderUnavailableError(
                "Groq could not be reached."
            ) from exc
        except self._sdk.APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 408:
                raise LLMTimeoutError("Groq request timed out (HTTP 408).") from exc
            if status_code in (401, 403):
                raise LLMAuthenticationError(
                    f"Groq rejected credentials or project access (HTTP {status_code})."
                ) from exc
            if isinstance(status_code, int) and status_code >= 500:
                raise LLMProviderUnavailableError(
                    f"Groq request failed with HTTP {status_code}."
                ) from exc
            body = getattr(exc, "body", None)
            error_body = body.get("error", body) if isinstance(body, dict) else {}
            if not isinstance(error_body, dict):
                error_body = {}
            provider_message = error_body.get("message")
            if isinstance(provider_message, str):
                provider_message = provider_message.strip()[:1000] or None
            else:
                provider_message = None
            error_code = error_body.get("code") or error_body.get("type")
            if not isinstance(error_code, str) or not error_code.strip():
                error_code = None

            raise LLMProviderResponseError(
                f"Groq rejected the request with HTTP {status_code}.",
                status_code=(
                    status_code
                    if isinstance(status_code, int) and not isinstance(status_code, bool)
                    else None
                ),
                error_code=error_code,
                provider_message=provider_message,
            ) from exc
        except self._sdk.APIError as exc:
            raise LLMProviderResponseError(
                "Groq SDK reported an API-level response error."
            ) from exc
        except TRANSPORT_ERRORS as exc:
            raise normalize_transport_error(exc, operation="Groq generation") from None

        return self._normalize_response(raw_response)

    def _normalize_response(self, raw_response: Any) -> LLMResponse:
        """Validate the SDK response shape before returning provider-neutral data."""
        try:
            choices = raw_response.choices
            if not choices:
                raise ValueError("completion contains no choices")
            choice = choices[0]
            message = choice.message
            text = message.content
            if not isinstance(text, str):
                raise ValueError("completion content is not text")

            raw_usage = getattr(raw_response, "usage", None)
            usage = None
            if raw_usage is not None:
                usage = LLMUsage(
                    prompt_tokens=getattr(raw_usage, "prompt_tokens", None),
                    completion_tokens=getattr(raw_usage, "completion_tokens", None),
                    total_tokens=getattr(raw_usage, "total_tokens", None),
                )

            model = getattr(raw_response, "model", None) or self.model
            finish_reason = getattr(choice, "finish_reason", None)
            groq_metadata = getattr(raw_response, "x_groq", None)
            request_id = (
                getattr(groq_metadata, "id", None)
                if groq_metadata is not None
                else None
            ) or getattr(raw_response, "id", None)

            return LLMResponse(
                text=text,
                model=model,
                finish_reason=finish_reason,
                usage=usage,
                request_id=request_id,
            )
        except LLMProviderResponseError:
            raise
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise LLMProviderResponseError(
                "Groq returned a malformed chat-completion response."
            ) from exc
