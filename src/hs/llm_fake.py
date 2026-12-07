"""Deterministic in-memory LLM provider for tests and offline development."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from .llm import (
    LLMError,
    LLMProviderResponseError,
    LLMRequest,
    LLMResponse,
)


class FakeLLMProvider:
    """Return preconfigured responses in order, without network or randomness.

    ``responses`` may be a single string/response or a sequence. A fixed
    ``error`` can be supplied to exercise provider-failure paths. Every
    accepted request is retained in ``requests`` for assertions.
    """

    def __init__(
        self,
        responses: str | LLMResponse | Sequence[str | LLMResponse] = (),
        *,
        error: LLMError | None = None,
        model: str = "fake-llm",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if error is not None and not isinstance(error, LLMError):
            raise TypeError("error must be an LLMError or None")

        if isinstance(responses, (str, LLMResponse)):
            response_items = [responses]
        else:
            if not isinstance(responses, Sequence):
                raise TypeError("responses must be a response or a sequence")
            response_items = list(responses)

        normalized: list[LLMResponse] = []
        for item in response_items:
            if isinstance(item, LLMResponse):
                normalized.append(item)
            elif isinstance(item, str):
                normalized.append(
                    LLMResponse(text=item, model=model, finish_reason="stop")
                )
            else:
                raise TypeError("each fake response must be str or LLMResponse")

        if error is not None and normalized:
            raise ValueError("configure responses or error, not both")

        self._responses = deque(normalized)
        self._error = error
        self.requests: list[LLMRequest] = []

    @property
    def remaining_responses(self) -> int:
        """Number of configured responses not yet consumed."""
        return len(self._responses)

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")
        self.requests.append(request)

        if self._error is not None:
            raise self._error
        if not self._responses:
            raise LLMProviderResponseError(
                "fake provider has no remaining configured responses"
            )
        return self._responses.popleft()
