"""Independent Gemini request admission for a synchronous failover router."""
from __future__ import annotations

from typing import Callable

from .llm import LLMProviderResponseError, LLMRequest


class GeminiRequestAdmission:
    """Validate unchanged requests against configured input/output limits.

    The injected counter is a model-specific estimate of the complete prompt.
    A safety margin accounts for framing differences, not provider quota.
    No generation is attempted when admission fails.
    """

    def __init__(self, counter: Callable[[LLMRequest], int], *, input_token_limit: int,
                 output_token_limit: int, safety_margin_tokens: int) -> None:
        if not callable(counter):
            raise TypeError("counter must be callable")
        for name, value, minimum in (("input_token_limit", input_token_limit, 1),
                                     ("output_token_limit", output_token_limit, 1),
                                     ("safety_margin_tokens", safety_margin_tokens, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if safety_margin_tokens >= input_token_limit:
            raise ValueError("safety margin must leave input capacity")
        self._counter = counter
        self.input_token_limit = input_token_limit
        self.output_token_limit = output_token_limit
        self.safety_margin_tokens = safety_margin_tokens

    def __call__(self, request: LLMRequest) -> None:
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")
        cap = request.max_output_tokens
        if cap is None or cap > self.output_token_limit:
            raise LLMProviderResponseError("Gemini admission requires a bounded output within its configured limit")
        count = self._counter(request)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise LLMProviderResponseError("Gemini admission received an invalid input token count")
        if count + self.safety_margin_tokens > self.input_token_limit:
            raise LLMProviderResponseError("Gemini admission rejected input token budget")
