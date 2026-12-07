"""Grounded RAG orchestration and explicit abstention outcomes.

This module handles deterministic no-evidence short-circuits and validates the
provider's answer/abstention response union. Malformed-output and provider-error
normalization are intentionally handled by the subsequent hardening step.
"""
from __future__ import annotations

import json
from time import perf_counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .citation_validation import (
    GroundedAnswer,
    GroundedAnswerValidator,
)
from .evidence import EvidenceCollection
from .evidence_ordering import EvidenceOrderer, EvidenceOrderingReport
from .llm import (
    LLMProvider,
    LLMProviderResponseError,
    LLMRequest,
    LLMResponse,
)
from .prompting import GroundedAnswerPromptBuilder
from .token_budget import (
    TokenBudget,
    TokenBudgetManager,
    TokenBudgetReport,
    TokenBudgetResult,
)


class RAGResponseValidationError(ValueError):
    """Raised when an LLM response is not a valid answer/abstention payload."""


class AbstentionReason(str, Enum):
    """Stable reasons explaining why the RAG engine did not answer."""

    NO_RETRIEVED_EVIDENCE = "no_retrieved_evidence"
    NO_EVIDENCE_WITHIN_TOKEN_BUDGET = "no_evidence_within_token_budget"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class Abstention:
    """A typed no-answer outcome, separate from a cited grounded answer."""

    reason: AbstentionReason

    def __post_init__(self) -> None:
        if not isinstance(self.reason, AbstentionReason):
            raise TypeError("reason must be an AbstentionReason")


@dataclass(frozen=True, slots=True)
class RAGExecutionTrace:
    "One RAG outcome with the evidence, budget and provider provenance."

    outcome: GroundedAnswer | Abstention
    retrieved_evidence: EvidenceCollection
    ordered_evidence: EvidenceCollection
    ordering_report: EvidenceOrderingReport
    selected_evidence: EvidenceCollection
    budget_report: TokenBudgetReport | None
    request: LLMRequest | None
    response: LLMResponse | None
    provider_latency_seconds: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, (GroundedAnswer, Abstention)):
            raise TypeError("outcome must be a GroundedAnswer or Abstention")
        if not isinstance(self.retrieved_evidence, EvidenceCollection):
            raise TypeError("retrieved_evidence must be an EvidenceCollection")
        if not isinstance(self.ordered_evidence, EvidenceCollection):
            raise TypeError("ordered_evidence must be an EvidenceCollection")
        if not isinstance(self.ordering_report, EvidenceOrderingReport):
            raise TypeError("ordering_report must be an EvidenceOrderingReport")
        retrieved_ids = tuple(item.evidence_id for item in self.retrieved_evidence.items)
        ordered_ids = tuple(item.evidence_id for item in self.ordered_evidence.items)
        if self.ordering_report.input_evidence_ids != retrieved_ids:
            raise ValueError("ordering report input IDs must match retrieved evidence")
        if self.ordering_report.retained_evidence_ids != ordered_ids:
            raise ValueError("ordering report retained IDs must match ordered evidence")
        if not isinstance(self.selected_evidence, EvidenceCollection):
            raise TypeError("selected_evidence must be an EvidenceCollection")
        if self.budget_report is not None and not isinstance(
            self.budget_report, TokenBudgetReport
        ):
            raise TypeError("budget_report must be a TokenBudgetReport or None")
        if self.request is not None and not isinstance(self.request, LLMRequest):
            raise TypeError("request must be an LLMRequest or None")
        if self.response is not None and not isinstance(self.response, LLMResponse):
            raise TypeError("response must be an LLMResponse or None")
        latency = self.provider_latency_seconds
        if latency is not None and (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or latency < 0
        ):
            raise ValueError("provider_latency_seconds must be non-negative or None")


class RAGResponseValidator:
    """Dispatch and validate the provider's discriminated response payload."""

    _ANSWER_FIELDS = frozenset({"status", "answer", "citations"})
    _ABSTENTION_FIELDS = frozenset({"status", "reason"})
    _MODEL_ABSTENTION_REASON = AbstentionReason.INSUFFICIENT_EVIDENCE.value

    def __init__(self, answer_validator: GroundedAnswerValidator | None = None) -> None:
        if answer_validator is None:
            answer_validator = GroundedAnswerValidator()
        if not isinstance(answer_validator, GroundedAnswerValidator):
            raise TypeError("answer_validator must be a GroundedAnswerValidator")
        self._answer_validator = answer_validator

    def validate(
        self,
        payload: object,
        evidence: EvidenceCollection,
    ) -> GroundedAnswer | Abstention:
        if not isinstance(evidence, EvidenceCollection):
            raise RAGResponseValidationError(
                "evidence must be an EvidenceCollection"
            )
        if not isinstance(payload, Mapping):
            raise RAGResponseValidationError("response payload must be a mapping")

        status = payload.get("status")
        if status == "answer":
            fields = set(payload)
            if fields != self._ANSWER_FIELDS:
                raise RAGResponseValidationError(
                    "answer response must contain exactly status, answer and citations fields"
                )
            return self._answer_validator.validate(
                {
                    "answer": payload["answer"],
                    "citations": payload["citations"],
                },
                evidence,
            )

        if status == "abstain":
            fields = set(payload)
            if fields != self._ABSTENTION_FIELDS:
                raise RAGResponseValidationError(
                    "abstention response must contain exactly status and reason fields"
                )
            reason = payload["reason"]
            if reason != self._MODEL_ABSTENTION_REASON:
                raise RAGResponseValidationError(
                    "model abstention reason must be insufficient_evidence"
                )
            return Abstention(AbstentionReason.INSUFFICIENT_EVIDENCE)

        raise RAGResponseValidationError("response status must be 'answer' or 'abstain'")


class GroundedRAGEngine:
    """Retrieve, budget, generate, and validate a citation-grounded response."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        context_builder: Any,
        prompt_builder: GroundedAnswerPromptBuilder,
        token_budget_manager: TokenBudgetManager,
        token_budget: TokenBudget,
        response_validator: RAGResponseValidator | None = None,
    ) -> None:
        if not callable(getattr(provider, "complete", None)):
            raise TypeError("provider must provide a callable complete method")
        if not callable(getattr(context_builder, "build", None)):
            raise TypeError("context_builder must provide a callable build method")
        if not callable(getattr(prompt_builder, "build", None)):
            raise TypeError("prompt_builder must provide a callable build method")
        if not callable(getattr(token_budget_manager, "fit", None)):
            raise TypeError("token_budget_manager must provide a callable fit method")
        if not isinstance(token_budget, TokenBudget):
            raise TypeError("token_budget must be a TokenBudget")
        if response_validator is None:
            response_validator = RAGResponseValidator()
        if not isinstance(response_validator, RAGResponseValidator):
            raise TypeError("response_validator must be a RAGResponseValidator")

        self._provider = provider
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._token_budget_manager = token_budget_manager
        self._token_budget = token_budget
        self._response_validator = response_validator
        self._evidence_orderer = EvidenceOrderer()

    def answer(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        k: int = 10,
    ) -> GroundedAnswer | Abstention:
        "Return only the outcome, preserving the original public contract."
        return self.answer_with_trace(query, mode=mode, k=k).outcome

    def answer_with_trace(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        k: int = 10,
    ) -> RAGExecutionTrace:
        "Return the outcome together with retrieval, budget and provider provenance."
        retrieved_evidence = self._context_builder.build(
            query, mode=mode, k=k
        )
        if not isinstance(retrieved_evidence, EvidenceCollection):
            raise TypeError("context_builder must return an EvidenceCollection")

        ordering_result = self._evidence_orderer.order(retrieved_evidence)
        ordered_evidence = ordering_result.evidence
        ordering_report = ordering_result.report

        empty_evidence = EvidenceCollection(())
        if not retrieved_evidence.items:
            return RAGExecutionTrace(
                outcome=Abstention(AbstentionReason.NO_RETRIEVED_EVIDENCE),
                retrieved_evidence=retrieved_evidence,
                ordered_evidence=ordered_evidence,
                ordering_report=ordering_report,
                selected_evidence=empty_evidence,
                budget_report=None,
                request=None,
                response=None,
                provider_latency_seconds=None,
            )

        messages_for_evidence = lambda selected: self._prompt_builder.build(
            query, selected
        )
        budget_result = self._token_budget_manager.fit(
            ordered_evidence,
            budget=self._token_budget,
            messages_for_evidence=messages_for_evidence,
        )
        if not isinstance(budget_result, TokenBudgetResult):
            raise TypeError("token_budget_manager.fit must return a TokenBudgetResult")
        selected_evidence = budget_result.evidence
        if not selected_evidence.items:
            return RAGExecutionTrace(
                outcome=Abstention(AbstentionReason.NO_EVIDENCE_WITHIN_TOKEN_BUDGET),
                retrieved_evidence=retrieved_evidence,
                ordered_evidence=ordered_evidence,
                ordering_report=ordering_report,
                selected_evidence=selected_evidence,
                budget_report=budget_result.report,
                request=None,
                response=None,
                provider_latency_seconds=None,
            )

        messages = messages_for_evidence(selected_evidence)
        request = LLMRequest(
            messages=messages,
            temperature=0.0,
            max_output_tokens=self._token_budget.max_output_tokens,
        )
        started = perf_counter()
        response = self._provider.complete(request)
        provider_latency_seconds = perf_counter() - started
        if not isinstance(response, LLMResponse):
            raise LLMProviderResponseError(
                "provider.complete must return an LLMResponse"
            )

        if response.finish_reason == "length":
            raise RAGResponseValidationError(
                "provider response was truncated because the output token limit was reached"
            )
        if not response.text.strip():
            raise RAGResponseValidationError(
                "provider returned empty response text"
            )

        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError as exc:
            raise RAGResponseValidationError(
                "provider response is not valid JSON"
            ) from exc

        outcome = self._response_validator.validate(payload, selected_evidence)
        return RAGExecutionTrace(
            outcome=outcome,
            retrieved_evidence=retrieved_evidence,
            ordered_evidence=ordered_evidence,
            ordering_report=ordering_report,
            selected_evidence=selected_evidence,
            budget_report=budget_result.report,
            request=request,
            response=response,
            provider_latency_seconds=provider_latency_seconds,
        )
