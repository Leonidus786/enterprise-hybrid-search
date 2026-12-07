"""Synchronous, single-process provider failover with explicit admission policy.

Wrap each adapter in its own bounded retry/pacing policy before constructing
this router. No SDK calls, retries or secret values are introduced here.
The admission callback must validate the unchanged request for the fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

from .llm import (
    LLMError, LLMProvider, LLMProviderResponseError, LLMProviderUnavailableError,
    LLMRateLimitError, LLMRequest, LLMResponse, LLMTimeoutError,
)


@dataclass(frozen=True, slots=True)
class ProviderAttempt:
    """One route-level outcome, not necessarily one underlying HTTP send."""

    provider: str
    status: str
    model: str | None = None
    error_type: str | None = None
    status_code: int | None = None
    elapsed_seconds: float | None = None


class FailoverLLMProvider:
    """Try primary, then at most one fallback route on eligible failures.

    The circuit opens after a primary availability/timeout/rate failure and
    allows a synchronous probe after cooldown. It is not a shared/distributed
    circuit breaker. HTTP 413 is request-specific and does not open the circuit.
    A successful transport response still requires the caller's RAG validation.
    """

    def __init__(
        self, primary: LLMProvider, fallback: LLMProvider, *,
        admit_fallback: Callable[[LLMRequest], None],
        primary_name: str = "groq", fallback_name: str = "gemini",
        cooldown_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not all(callable(getattr(p, "complete", None)) for p in (primary, fallback)):
            raise TypeError("providers must expose complete")
        if primary is fallback:
            raise ValueError("providers must be distinct")
        if not callable(admit_fallback) or not callable(clock):
            raise TypeError("fallback admission and clock must be callable")
        if (not isinstance(primary_name, str) or not primary_name.strip()
                or not isinstance(fallback_name, str) or not fallback_name.strip()
                or primary_name == fallback_name):
            raise ValueError("provider names must be distinct non-empty strings")
        if (isinstance(cooldown_seconds, bool) or not isinstance(cooldown_seconds, (int, float))
                or not math.isfinite(cooldown_seconds) or cooldown_seconds <= 0):
            raise ValueError("cooldown_seconds must be finite and positive")
        self._primary = primary
        self._fallback = fallback
        self._admit_fallback = admit_fallback
        self._primary_name = primary_name
        self._fallback_name = fallback_name
        self._cooldown = float(cooldown_seconds)
        self._clock = clock
        self._open_until: float | None = None
        self.reset_trace()

    def reset_trace(self) -> None:
        """Clear per-request telemetry without changing circuit state."""
        self.last_attempts: tuple[ProviderAttempt, ...] = ()
        self.last_provider: str | None = None
        self.last_fallback_reason: str | None = None

    def _record_error(self, name: str, status: str, error: LLMError, elapsed: float | None = None) -> None:
        self.last_attempts += (ProviderAttempt(
            name, status, error_type=type(error).__name__,
            status_code=getattr(error, "status_code", None), elapsed_seconds=elapsed,
        ),)

    def _send(self, name: str, provider: LLMProvider, request: LLMRequest) -> LLMResponse:
        started = self._clock()
        try:
            response = provider.complete(request)
            if not isinstance(response, LLMResponse):
                raise LLMProviderResponseError("provider.complete must return an LLMResponse")
        except LLMError as error:
            self._record_error(name, "error", error, self._clock() - started)
            raise
        self.last_attempts += (ProviderAttempt(name, "completed", model=response.model,
                                               elapsed_seconds=self._clock() - started),)
        self.last_provider = name
        return response

    def _send_fallback(self, request: LLMRequest) -> LLMResponse:
        try:
            self._admit_fallback(request)
        except LLMError as error:
            self._record_error(self._fallback_name, "blocked", error)
            raise
        return self._send(self._fallback_name, self._fallback, request)

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.reset_trace()
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")
        if self._open_until is not None and self._clock() < self._open_until:
            self.last_attempts += (ProviderAttempt(self._primary_name, "skipped"),)
            self.last_fallback_reason = "circuit_open"
            return self._send_fallback(request)
        try:
            response = self._send(self._primary_name, self._primary, request)
        except (LLMRateLimitError, LLMProviderUnavailableError, LLMTimeoutError) as error:
            retry_after = getattr(error, "retry_after_seconds", None) or 0.0
            self._open_until = self._clock() + max(self._cooldown, retry_after)
            self.last_fallback_reason = type(error).__name__
            return self._send_fallback(request)
        except LLMProviderResponseError as error:
            if error.status_code != 413:
                raise
            self.last_fallback_reason = type(error).__name__
            return self._send_fallback(request)
        self._open_until = None
        return response
