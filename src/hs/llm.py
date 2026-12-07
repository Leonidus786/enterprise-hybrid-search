"""Provider-neutral, synchronous chat-completion contracts.

The core package deliberately has no dependency on a vendor SDK. Provider
adapters implement :class:`LLMProvider` and translate these contracts to/from
their vendor-specific request and response formats.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol, runtime_checkable


MessageRole = Literal["system", "developer", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """One plain-text chat message in a provider-neutral conversation."""

    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "developer", "user", "assistant"):
            raise ValueError("role must be system, developer, user, or assistant")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("message content must be a non-empty string")


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Validated input to a synchronous chat-completion provider."""

    messages: tuple[LLMMessage, ...]
    temperature: float = 0.0
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        try:
            messages = tuple(self.messages)
        except TypeError as exc:
            raise TypeError("messages must be an iterable of LLMMessage values") from exc
        if not messages:
            raise ValueError("messages must contain at least one message")
        if any(not isinstance(message, LLMMessage) for message in messages):
            raise TypeError("every messages item must be an LLMMessage")
        if not any(message.role == "user" for message in messages):
            raise ValueError("messages must contain at least one user message")
        object.__setattr__(self, "messages", messages)

        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, (int, float)
        ):
            raise TypeError("temperature must be a finite number")
        temperature = float(self.temperature)
        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        object.__setattr__(self, "temperature", temperature)

        if self.max_output_tokens is not None and (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer or None")


@dataclass(frozen=True, slots=True)
class LLMUsage:
    """Provider-reported token counts; unavailable values remain ``None``."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        values = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        for name, value in zip(
            ("prompt_tokens", "completion_tokens", "total_tokens"), values
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if (
            self.prompt_tokens is not None
            and self.completion_tokens is not None
            and self.total_tokens is not None
            and self.total_tokens != self.prompt_tokens + self.completion_tokens
        ):
            raise ValueError("total_tokens must equal prompt_tokens + completion_tokens")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized text completion returned by an LLM provider."""

    text: str
    model: str | None = None
    finish_reason: str | None = None
    usage: LLMUsage | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("response text must be a string")
        for name in ("model", "finish_reason", "request_id"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} must be a non-empty string or None")
        if self.usage is not None and not isinstance(self.usage, LLMUsage):
            raise TypeError("usage must be LLMUsage or None")


class LLMError(RuntimeError):
    """Base class for controlled provider and provider-response failures."""


class LLMProviderUnavailableError(LLMError):
    """The configured provider cannot currently serve requests."""


class LLMAuthenticationError(LLMError):
    """The provider rejected configured credentials or project permissions."""


class LLMRateLimitError(LLMError):
    """A provider rate limit, with conservative retry metadata when available."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_seconds: float | None = None,
        error_code: str | None = None,
        provider_message: str | None = None,
        status_code: int | None = None,
    ) -> None:
        if not isinstance(message, str) or not message:
            raise ValueError("message must be a non-empty string")
        if not isinstance(retryable, bool):
            raise TypeError("retryable must be a bool")
        if retry_after_seconds is not None:
            if isinstance(retry_after_seconds, bool) or not isinstance(
                retry_after_seconds, (int, float)
            ):
                raise TypeError("retry_after_seconds must be a finite non-negative number or None")
            retry_after_seconds = float(retry_after_seconds)
            if not math.isfinite(retry_after_seconds) or retry_after_seconds < 0:
                raise ValueError("retry_after_seconds must be a finite non-negative number or None")
        if error_code is not None and not isinstance(error_code, str):
            raise TypeError("error_code must be a string or None")
        if provider_message is not None and not isinstance(provider_message, str):
            raise TypeError("provider_message must be a string or None")
        if status_code is not None and (
            isinstance(status_code, bool) or not isinstance(status_code, int)
        ):
            raise TypeError("status_code must be an integer or None")

        super().__init__(message)
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.error_code = error_code
        self.provider_message = provider_message
        self.status_code = status_code


class LLMTimeoutError(LLMError):
    """The provider request exceeded its configured time limit."""


class LLMProviderResponseError(LLMError):
    "The provider returned a response that cannot satisfy the contract."

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        provider_message: str | None = None,
    ) -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if status_code is not None and (
            isinstance(status_code, bool) or not isinstance(status_code, int)
        ):
            raise TypeError("status_code must be an integer or None")
        for name, value in (
            ("error_code", error_code),
            ("provider_message", provider_message),
        ):
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None")
            if value is not None and not value.strip():
                raise ValueError(f"{name} must be a non-empty string or None")

        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.provider_message = provider_message


@runtime_checkable
class LLMProvider(Protocol):
    """Synchronous provider contract used by the RAG orchestration layer."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return one normalized completion or raise an ``LLMError``."""
        ...
