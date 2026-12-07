"""Tests for Phase 4.12 malformed LLM outputs and provider failures."""

from __future__ import annotations

import json

import pytest

from hs.chunking import Chunk
from hs.evidence import Evidence, EvidenceCollection
from hs.llm import (
    LLMAuthenticationError,
    LLMProviderResponseError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
)
from hs.llm_fake import FakeLLMProvider
from hs.prompting import GroundedAnswerPromptBuilder
from hs.rag import GroundedRAGEngine, RAGResponseValidationError
from hs.token_budget import TokenBudget, TokenBudgetManager


_QUERY = "What does the source say about hybrid retrieval?"
_VALID_ABSTENTION = json.dumps(
    {"status": "abstain", "reason": "insufficient_evidence"}
)


def make_evidence() -> EvidenceCollection:
    chunk = Chunk(
        chunk_id="doc-1#0",
        doc_id="doc-1",
        text="Hybrid retrieval combines lexical and semantic search.",
        source="handbook/retrieval.md",
        title="Retrieval handbook",
    )
    return EvidenceCollection((Evidence(evidence_id="E1", rank=1, chunk=chunk),))


class StaticContextBuilder:
    def build(self, query: str, *, mode: str = "hybrid", k: int = 10):
        return make_evidence()


class CharacterTokenCounter:
    def count_messages(self, messages) -> int:
        return sum(len(message.content) for message in messages)


class WrongResponseProvider:
    def complete(self, request):
        return {"text": _VALID_ABSTENTION}


class UnexpectedFailureProvider:
    def complete(self, request):
        raise RuntimeError("unexpected provider programming failure")


def make_engine(provider) -> GroundedRAGEngine:
    counter = CharacterTokenCounter()
    return GroundedRAGEngine(
        provider=provider,
        context_builder=StaticContextBuilder(),
        prompt_builder=GroundedAnswerPromptBuilder(),
        token_budget_manager=TokenBudgetManager(counter),
        token_budget=TokenBudget(
            context_window_tokens=200_000,
            max_output_tokens=2_048,
            safety_margin_tokens=128,
        ),
    )


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_provider_text_becomes_controlled_rag_validation_error(text: str) -> None:
    provider = FakeLLMProvider(LLMResponse(text=text, finish_reason="stop"))

    with pytest.raises(RAGResponseValidationError, match="empty"):
        make_engine(provider).answer(_QUERY)


@pytest.mark.parametrize(
    "text",
    [
        "not-json",
        '{"status":"abstain"',
        '```json\n{"status":"abstain","reason":"insufficient_evidence"}\n```',
    ],
)
def test_malformed_json_becomes_controlled_rag_validation_error(text: str) -> None:
    provider = FakeLLMProvider(LLMResponse(text=text, finish_reason="stop"))

    with pytest.raises(RAGResponseValidationError, match="valid JSON"):
        make_engine(provider).answer(_QUERY)


def test_length_finish_reason_is_rejected_as_truncated_even_if_text_parses() -> None:
    provider = FakeLLMProvider(
        LLMResponse(text=_VALID_ABSTENTION, finish_reason="length")
    )

    with pytest.raises(RAGResponseValidationError, match="truncated"):
        make_engine(provider).answer(_QUERY)


def test_valid_json_with_wrong_top_level_shape_is_a_controlled_validation_error() -> None:
    provider = FakeLLMProvider(LLMResponse(text='["not", "an", "object"]'))

    with pytest.raises(RAGResponseValidationError, match="mapping"):
        make_engine(provider).answer(_QUERY)


def test_provider_returning_wrong_contract_type_raises_typed_provider_error() -> None:
    with pytest.raises(LLMProviderResponseError, match="LLMResponse"):
        make_engine(WrongResponseProvider()).answer(_QUERY)


@pytest.mark.parametrize(
    "error_type",
    [
        LLMProviderUnavailableError,
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMTimeoutError,
        LLMProviderResponseError,
    ],
)
def test_provider_neutral_errors_are_preserved_without_becoming_abstentions(
    error_type,
) -> None:
    error = error_type("controlled provider failure")
    provider = FakeLLMProvider(error=error)

    with pytest.raises(error_type) as raised:
        make_engine(provider).answer_with_trace(_QUERY)

    assert raised.value is error
    assert len(provider.requests) == 1


def test_unexpected_provider_programming_error_is_not_silently_swallowed() -> None:
    with pytest.raises(RuntimeError, match="programming failure"):
        make_engine(UnexpectedFailureProvider()).answer(_QUERY)
