"""End-to-end tests for the SciFact-specific grounded RAG engine.

The retrieval backend and token counter are deterministic test doubles. The
production evidence context builder, SciFact prompt/validator contracts, token
budget manager, and fake LLM provider are exercised without network access.
"""

from __future__ import annotations

import json

import pytest

from hs.chunking import Chunk
from hs.context_builder import EvidenceContextBuilder
from hs.evidence import EvidenceCollection
from hs.llm import (
    LLMProviderUnavailableError,
    LLMResponse,
    LLMUsage,
)
from hs.llm_fake import FakeLLMProvider
from hs.scifact_rag import (
    SciFactAbstentionReason,
    SciFactPromptBuilder,
    SciFactRAGEngine,
    SciFactRAGResponseValidationError,
)
from hs.token_budget import TokenBudget, TokenBudgetManager


_QUERY = "Does the intervention reduce mortality?"


class DeterministicSearchPipeline:
    """Small deterministic search boundary exposing the production contract."""

    def __init__(self, chunks: list[Chunk], result_ids: list[str]) -> None:
        self.chunks = list(chunks)
        self.result_ids = tuple(result_ids)
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, mode: str = "hybrid", k: int = 10) -> tuple[str, ...]:
        self.calls.append((query, mode, k))
        return self.result_ids[:k]


class CharacterTokenCounter:
    """Stable test counter; character counts are not production token estimates."""

    def count_messages(self, messages) -> int:
        return sum(len(message.content) for message in messages)


class CounterMustNotBeCalled:
    def count_messages(self, messages) -> int:
        raise AssertionError("empty retrieval must short-circuit before token counting")


def make_chunk(
    chunk_id: str,
    doc_id: str,
    sentences: list[str],
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=" ".join(sentences),
        title=f"SciFact document {doc_id}",
        metadata={"scifact_abstract_sentences": list(sentences)},
    )


def make_engine(
    pipeline: DeterministicSearchPipeline,
    provider: FakeLLMProvider,
    *,
    budget: TokenBudget | None = None,
    counter=None,
):
    prompt_builder = SciFactPromptBuilder()
    if counter is None:
        counter = CharacterTokenCounter()
    if budget is None:
        budget = TokenBudget(
            context_window_tokens=30_000,
            max_output_tokens=512,
            safety_margin_tokens=128,
        )
    engine = SciFactRAGEngine(
        provider=provider,
        context_builder=EvidenceContextBuilder(pipeline),
        prompt_builder=prompt_builder,
        token_budget_manager=TokenBudgetManager(counter),
        token_budget=budget,
    )
    return engine, prompt_builder, counter


def budget_for_first_evidence(first: Chunk) -> TokenBudget:
    """Set input capacity to exactly the prompt containing only E1."""
    prompt_builder = SciFactPromptBuilder()
    counter = CharacterTokenCounter()
    from hs.evidence import Evidence, EvidenceCollection

    one_item = EvidenceCollection((Evidence("E1", 1, first),))
    one_item_tokens = counter.count_messages(prompt_builder.build(_QUERY, one_item))
    output_tokens = 256
    safety_margin = 32
    return TokenBudget(
        context_window_tokens=one_item_tokens + output_tokens + safety_margin,
        max_output_tokens=output_tokens,
        safety_margin_tokens=safety_margin,
    )


def budget_for_empty_evidence() -> TokenBudget:
    prompt_builder = SciFactPromptBuilder()
    counter = CharacterTokenCounter()
    fixed_tokens = counter.count_messages(
        prompt_builder.build(_QUERY, EvidenceCollection(()))
    )
    output_tokens = 128
    safety_margin = 16
    return TokenBudget(
        context_window_tokens=fixed_tokens + output_tokens + safety_margin,
        max_output_tokens=output_tokens,
        safety_margin_tokens=safety_margin,
    )


def test_retrieval_to_provider_to_validated_prediction_preserves_provenance() -> None:
    first = make_chunk("101#0", "101", ["The intervention reduced mortality.", "The effect was sustained."])
    second = make_chunk("202#0", "202", ["The trial found a mortality benefit."])
    pipeline = DeterministicSearchPipeline([first, second], ["202#0", "101#0"])
    raw_response = LLMResponse(
        text=json.dumps(
            {
                "evidence": {
                    "E1": {"label": "SUPPORT", "sentences": [0]},
                    "E2": {"label": "SUPPORT", "sentences": [1]},
                }
            }
        ),
        model="fake-scifact-model",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=31, completion_tokens=17, total_tokens=48),
        request_id="request-scifact-001",
    )
    provider = FakeLLMProvider(raw_response)
    engine, _, _ = make_engine(pipeline, provider)

    result = engine.run(_QUERY, mode="hybrid", k=2)

    assert result.prediction == {
        "202": {"label": "SUPPORT", "sentences": [0]},
        "101": {"label": "SUPPORT", "sentences": [1]},
    }
    assert [item.doc_id for item in result.retrieved_evidence.items] == ["202", "101"]
    assert [item.doc_id for item in result.selected_evidence.items] == ["202", "101"]
    assert result.budget_report.included_evidence_ids == ("E1", "E2")
    assert result.budget_report.excluded_evidence_ids == ()
    assert result.response == raw_response
    assert result.abstention_reason is None
    assert pipeline.calls == [(_QUERY, "hybrid", 2)]
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert [message.role for message in request.messages] == ["system", "user"]
    assert request.temperature == 0.0
    assert request.max_output_tokens == 512
    prompt = request.messages[-1].content
    assert '"evidence_id": "E1"' in prompt
    assert '"evidence_id": "E2"' in prompt


def test_empty_retrieval_returns_nei_without_counter_or_provider_call() -> None:
    chunk = make_chunk("unused#0", "unused", ["This document is not retrieved."])
    pipeline = DeterministicSearchPipeline([chunk], [])
    provider = FakeLLMProvider('{"evidence":{}}')
    engine, _, _ = make_engine(
        pipeline,
        provider,
        counter=CounterMustNotBeCalled(),
    )

    result = engine.run(_QUERY)

    assert result.prediction == {}
    assert result.retrieved_evidence.items == ()
    assert result.selected_evidence.items == ()
    assert result.budget_report is None
    assert result.response is None
    assert result.abstention_reason is SciFactAbstentionReason.NO_RETRIEVED_EVIDENCE
    assert provider.requests == []
    assert provider.remaining_responses == 1


def test_budget_excluding_all_evidence_returns_nei_without_provider_call() -> None:
    first = make_chunk("101#0", "101", ["A sentence that cannot fit."])
    pipeline = DeterministicSearchPipeline([first], ["101#0"])
    provider = FakeLLMProvider('{"evidence":{}}')
    engine, _, _ = make_engine(
        pipeline,
        provider,
        budget=budget_for_empty_evidence(),
    )

    result = engine.run(_QUERY, k=1)

    assert result.prediction == {}
    assert len(result.retrieved_evidence.items) == 1
    assert result.selected_evidence.items == ()
    assert result.budget_report.included_evidence_ids == ()
    assert result.budget_report.excluded_evidence_ids == ("E1",)
    assert result.response is None
    assert result.abstention_reason is SciFactAbstentionReason.NO_EVIDENCE_WITHIN_TOKEN_BUDGET
    assert provider.requests == []


def test_budgeted_request_contains_only_selected_evidence_prefix() -> None:
    first = make_chunk("101#0", "101", ["The intervention reduced mortality."])
    excluded_text = "EXCLUDED_SENTINEL " + ("This sentence must not be sent. " * 100)
    second = make_chunk("202#0", "202", [excluded_text])
    pipeline = DeterministicSearchPipeline([first, second], ["101#0", "202#0"])
    provider = FakeLLMProvider(
        json.dumps({"evidence": {"E1": {"label": "SUPPORT", "sentences": [0]}}})
    )
    engine, _, _ = make_engine(
        pipeline,
        provider,
        budget=budget_for_first_evidence(first),
    )

    result = engine.run(_QUERY, k=2)

    assert result.prediction == {"101": {"label": "SUPPORT", "sentences": [0]}}
    assert [item.evidence_id for item in result.retrieved_evidence.items] == ["E1", "E2"]
    assert [item.evidence_id for item in result.selected_evidence.items] == ["E1"]
    assert result.budget_report.included_evidence_ids == ("E1",)
    assert result.budget_report.excluded_evidence_ids == ("E2",)
    prompt = provider.requests[0].messages[-1].content
    assert "The intervention reduced mortality." in prompt
    assert "EXCLUDED_SENTINEL" not in prompt
    assert '"evidence_id": "E2"' not in prompt


def test_citation_to_budget_excluded_evidence_is_rejected() -> None:
    first = make_chunk("101#0", "101", ["The intervention reduced mortality."])
    second = make_chunk("202#0", "202", ["The excluded document is not available to the model."])
    pipeline = DeterministicSearchPipeline([first, second], ["101#0", "202#0"])
    provider = FakeLLMProvider(
        json.dumps({"evidence": {"E2": {"label": "SUPPORT", "sentences": [0]}}})
    )
    engine, _, _ = make_engine(
        pipeline,
        provider,
        budget=budget_for_first_evidence(first),
    )

    with pytest.raises(SciFactRAGResponseValidationError, match="unknown retrieved evidence handle"):
        engine.run(_QUERY, k=2)

    assert len(provider.requests) == 1
    prompt = provider.requests[0].messages[-1].content
    assert '"evidence_id": "E2"' not in prompt


@pytest.mark.parametrize(
    "response, message",
    [
        ("not-json", "valid JSON"),
        ("   ", "empty response"),
        (LLMResponse(text='{"evidence":', finish_reason="length"), "truncated"),
    ],
)
def test_malformed_or_truncated_provider_output_fails_closed(response, message) -> None:
    chunk = make_chunk("101#0", "101", ["A retrieved abstract sentence."])
    pipeline = DeterministicSearchPipeline([chunk], ["101#0"])
    provider = FakeLLMProvider(response)
    engine, _, _ = make_engine(pipeline, provider)

    with pytest.raises(SciFactRAGResponseValidationError, match=message):
        engine.run(_QUERY, k=1)

    assert len(provider.requests) == 1


def test_provider_unavailable_error_propagates_as_infrastructure_failure() -> None:
    chunk = make_chunk("101#0", "101", ["A retrieved abstract sentence."])
    pipeline = DeterministicSearchPipeline([chunk], ["101#0"])
    provider = FakeLLMProvider(error=LLMProviderUnavailableError("provider offline"))
    engine, _, _ = make_engine(pipeline, provider)

    with pytest.raises(LLMProviderUnavailableError, match="provider offline"):
        engine.run(_QUERY, k=1)

    assert len(provider.requests) == 1



def test_scifact_engine_applies_evidence_ordering_and_preserves_provenance() -> None:
    first_a = Chunk(
        chunk_id="101#0",
        doc_id="101",
        text="First passage from source A.",
        source="source-a",
        title="Document 101",
        metadata={"scifact_abstract_sentences": ["First passage from source A."]},
    )
    second_a = Chunk(
        chunk_id="202#0",
        doc_id="202",
        text="Second passage from source A.",
        source="source-a",
        title="Document 202",
        metadata={"scifact_abstract_sentences": ["Second passage from source A."]},
    )
    first_b = Chunk(
        chunk_id="303#0",
        doc_id="303",
        text="First passage from source B.",
        source="source-b",
        title="Document 303",
        metadata={"scifact_abstract_sentences": ["First passage from source B."]},
    )
    pipeline = DeterministicSearchPipeline(
        [first_a, second_a, first_b],
        ["101#0", "202#0", "303#0"],
    )
    provider = FakeLLMProvider(
        json.dumps({"evidence": {"E1": {"label": "SUPPORT", "sentences": [0]}}})
    )
    engine, _, _ = make_engine(pipeline, provider)

    result = engine.run(_QUERY, k=3)

    assert tuple(item.evidence_id for item in result.retrieved_evidence.items) == (
        "E1", "E2", "E3"
    )
    assert tuple(item.evidence_id for item in result.ordered_evidence.items) == (
        "E1", "E3", "E2"
    )
    assert tuple(item.doc_id for item in result.ordered_evidence.items) == (
        "101", "303", "202"
    )
    assert tuple(item.rank for item in result.ordered_evidence.items) == (1, 3, 2)
    assert result.ordering_report.input_evidence_ids == ("E1", "E2", "E3")
    assert result.ordering_report.retained_evidence_ids == ("E1", "E3", "E2")
    assert result.ordering_report.deduplicated_evidence_ids == ()
    assert result.ordering_report.source_count == 2
    assert tuple(item.evidence_id for item in result.selected_evidence.items) == (
        "E1", "E3", "E2"
    )
