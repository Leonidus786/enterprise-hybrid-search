"""Deterministic integration regressions for the grounded RAG path.

These tests use the real EvidenceContextBuilder, TokenBudgetManager,
prompt builder, response validator, and fake provider. Only the retrieval
backend is deterministic test data; no embedding model, network, or live LLM
provider is involved.
"""

from __future__ import annotations

import json

import pytest

from hs.chunking import Chunk
from hs.citation_validation import CitationValidationError, GroundedAnswer
from hs.context_builder import EvidenceContextBuilder
from hs.evidence import Evidence, EvidenceCollection
from hs.llm_fake import FakeLLMProvider
from hs.prompting import GroundedAnswerPromptBuilder
from hs.rag import Abstention, AbstentionReason, GroundedRAGEngine, RAGExecutionTrace
from hs.token_budget import TokenBudget, TokenBudgetManager


_QUERY = "What does the source say about hybrid retrieval?"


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
    text: str,
    *,
    source: str | None = "docs/retrieval.md",
    title: str | None = "Retrieval notes",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        source=source,
        title=title,
    )


def make_engine(
    pipeline: DeterministicSearchPipeline,
    provider: FakeLLMProvider,
    *,
    budget: TokenBudget | None = None,
    counter=None,
):
    prompt_builder = GroundedAnswerPromptBuilder()
    if counter is None:
        counter = CharacterTokenCounter()
    if budget is None:
        budget = TokenBudget(
            context_window_tokens=20_000,
            max_output_tokens=256,
            safety_margin_tokens=64,
        )
    engine = GroundedRAGEngine(
        provider=provider,
        context_builder=EvidenceContextBuilder(pipeline),
        prompt_builder=prompt_builder,
        token_budget_manager=TokenBudgetManager(counter),
        token_budget=budget,
    )
    return engine, prompt_builder


def budget_for_first_evidence(chunk: Chunk) -> TokenBudget:
    """Set input capacity to exactly the prompt containing only E1."""
    prompt_builder = GroundedAnswerPromptBuilder()
    counter = CharacterTokenCounter()
    one_item = EvidenceCollection((Evidence(evidence_id="E1", rank=1, chunk=chunk),))
    one_item_tokens = counter.count_messages(prompt_builder.build(_QUERY, one_item))
    output_tokens = 128
    safety_margin = 16
    return TokenBudget(
        context_window_tokens=one_item_tokens + output_tokens + safety_margin,
        max_output_tokens=output_tokens,
        safety_margin_tokens=safety_margin,
    )


def test_real_context_builder_to_fake_provider_returns_ranked_grounded_answer() -> None:
    lexical = make_chunk(
        "lexical#0", "lexical", "BM25 ranks lexical term overlap."
    )
    semantic = make_chunk(
        "semantic#0", "semantic", "Dense retrieval captures semantic similarity."
    )
    pipeline = DeterministicSearchPipeline(
        [lexical, semantic], ["semantic#0", "lexical#0"]
    )
    provider = FakeLLMProvider(
        json.dumps(
            {
                "status": "answer",
                "answer": "Dense retrieval captures semantic similarity.",
                "citations": [
                    {"evidence_id": "E1", "quote": "semantic similarity"}
                ],
            }
        )
    )
    engine, _ = make_engine(pipeline, provider)

    result = engine.answer(_QUERY, mode="hybrid_rerank", k=2)

    assert isinstance(result, GroundedAnswer)
    assert result.answer == "Dense retrieval captures semantic similarity."
    assert result.citations[0].evidence_id == "E1"
    assert pipeline.calls == [(_QUERY, "hybrid_rerank", 2)]
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert [message.role for message in request.messages] == ["system", "user"]
    user_content = request.messages[-1].content
    assert user_content.index('"evidence_id": "E1"') < user_content.index(
        '"evidence_id": "E2"'
    )
    assert user_content.index(semantic.text) < user_content.index(lexical.text)
    assert request.temperature == 0.0
    assert request.max_output_tokens == 256


def test_budgeted_real_context_flow_sends_only_the_retrieval_prefix() -> None:
    first = make_chunk("first#0", "first", "BM25 ranks lexical term overlap.")
    excluded_text = "EXCLUDED_EVIDENCE_SENTINEL " + (
        "Additional evidence that must not enter the prompt. " * 80
    )
    second = make_chunk("second#0", "second", excluded_text)
    pipeline = DeterministicSearchPipeline([first, second], ["first#0", "second#0"])
    provider = FakeLLMProvider(
        json.dumps(
            {
                "status": "answer",
                "answer": "BM25 ranks lexical term overlap.",
                "citations": [
                    {"evidence_id": "E1", "quote": "lexical term overlap"}
                ],
            }
        )
    )
    budget = budget_for_first_evidence(first)
    engine, _ = make_engine(pipeline, provider, budget=budget)

    result = engine.answer(_QUERY, k=2)

    assert isinstance(result, GroundedAnswer)
    assert len(provider.requests) == 1
    user_content = provider.requests[0].messages[-1].content
    assert first.text in user_content
    assert excluded_text not in user_content
    assert '"evidence_id": "E1"' in user_content
    assert '"evidence_id": "E2"' not in user_content


def test_citation_to_budget_excluded_evidence_is_rejected_end_to_end() -> None:
    first = make_chunk("first#0", "first", "BM25 ranks lexical term overlap.")
    excluded_text = "Dense retrieval captures a different semantic passage."
    second = make_chunk("second#0", "second", excluded_text)
    pipeline = DeterministicSearchPipeline([first, second], ["first#0", "second#0"])
    provider = FakeLLMProvider(
        json.dumps(
            {
                "status": "answer",
                "answer": "Dense retrieval captures a different semantic passage.",
                "citations": [
                    {"evidence_id": "E2", "quote": excluded_text}
                ],
            }
        )
    )
    engine, _ = make_engine(
        pipeline,
        provider,
        budget=budget_for_first_evidence(first),
    )

    with pytest.raises(CitationValidationError):
        engine.answer(_QUERY, k=2)

    assert len(provider.requests) == 1
    user_content = provider.requests[0].messages[-1].content
    assert first.text in user_content
    assert excluded_text not in user_content
    assert '"evidence_id": "E2"' not in user_content


def test_empty_real_retrieval_abstains_without_token_count_or_provider_call() -> None:
    chunk = make_chunk("unused#0", "unused", "This chunk is not retrieved.")
    pipeline = DeterministicSearchPipeline([chunk], [])
    provider = FakeLLMProvider('{"status":"abstain","reason":"insufficient_evidence"}')
    engine, _ = make_engine(pipeline, provider, counter=CounterMustNotBeCalled())

    result = engine.answer(_QUERY)

    assert result == Abstention(AbstentionReason.NO_RETRIEVED_EVIDENCE)
    assert pipeline.calls == [(_QUERY, "hybrid", 10)]
    assert provider.requests == []
    assert provider.remaining_responses == 1


def test_identical_inputs_produce_identical_request_and_grounded_result() -> None:
    chunk_text = "Hybrid retrieval combines lexical and semantic search."
    response = json.dumps(
        {
            "status": "answer",
            "answer": chunk_text,
            "citations": [
                {"evidence_id": "E1", "quote": "lexical and semantic search"}
            ],
        }
    )

    def execute_once():
        chunk = make_chunk("hybrid#0", "hybrid", chunk_text)
        pipeline = DeterministicSearchPipeline([chunk], ["hybrid#0"])
        provider = FakeLLMProvider(response)
        engine, _ = make_engine(pipeline, provider)
        result = engine.answer(_QUERY, mode="hybrid", k=1)
        return result, provider.requests[0]

    first_result, first_request = execute_once()
    second_result, second_request = execute_once()

    assert first_result == second_result
    assert first_request == second_request

def test_answer_with_trace_preserves_retrieval_budget_and_provider_metadata() -> None:
    lexical = make_chunk("lexical#0", "lexical", "BM25 ranks lexical term overlap.")
    semantic = make_chunk("semantic#0", "semantic", "Dense retrieval captures semantic similarity.")
    pipeline = DeterministicSearchPipeline(
        [lexical, semantic], ["semantic#0", "lexical#0"]
    )
    provider = FakeLLMProvider(
        json.dumps({
            "status": "answer",
            "answer": "Dense retrieval captures semantic similarity.",
            "citations": [{"evidence_id": "E1", "quote": "semantic similarity"}],
        })
    )
    engine, _ = make_engine(pipeline, provider)

    trace = engine.answer_with_trace(_QUERY, mode="hybrid_rerank", k=2)

    assert type(trace).__name__ == "RAGExecutionTrace"
    assert isinstance(trace.outcome, GroundedAnswer)
    assert tuple(item.evidence_id for item in trace.retrieved_evidence.items) == ("E1", "E2")
    assert tuple(item.evidence_id for item in trace.selected_evidence.items) == ("E1", "E2")
    assert trace.budget_report is not None
    assert trace.budget_report.included_evidence_ids == ("E1", "E2")
    assert trace.request == provider.requests[0]
    assert trace.response is not None
    assert trace.provider_latency_seconds is not None
    assert trace.provider_latency_seconds >= 0.0


def test_answer_with_trace_preserves_empty_retrieval_abstention_without_provider_call() -> None:
    pipeline = DeterministicSearchPipeline([], [])
    provider = FakeLLMProvider('{"status":"abstain","reason":"insufficient_evidence"}')
    engine, _ = make_engine(pipeline, provider, counter=CounterMustNotBeCalled())

    trace = engine.answer_with_trace(_QUERY)

    assert trace.outcome == Abstention(AbstentionReason.NO_RETRIEVED_EVIDENCE)
    assert trace.retrieved_evidence.items == ()
    assert trace.selected_evidence.items == ()
    assert trace.budget_report is None
    assert trace.request is None
    assert trace.response is None
    assert trace.provider_latency_seconds is None
    assert provider.requests == []


def test_answer_with_trace_distinguishes_retrieved_from_budget_selected_evidence() -> None:
    first = make_chunk("first#0", "first", "BM25 ranks lexical term overlap.")
    second_text = "EXCLUDED_EVIDENCE_SENTINEL " + ("Additional evidence not selected. " * 80)
    second = make_chunk("second#0", "second", second_text)
    pipeline = DeterministicSearchPipeline([first, second], ["first#0", "second#0"])
    provider = FakeLLMProvider(
        json.dumps({
            "status": "answer",
            "answer": "BM25 ranks lexical term overlap.",
            "citations": [{"evidence_id": "E1", "quote": "lexical term overlap"}],
        })
    )
    engine, _ = make_engine(pipeline, provider, budget=budget_for_first_evidence(first))

    trace = engine.answer_with_trace(_QUERY, k=2)

    assert tuple(item.evidence_id for item in trace.retrieved_evidence.items) == ("E1", "E2")
    assert tuple(item.evidence_id for item in trace.selected_evidence.items) == ("E1",)
    assert trace.budget_report is not None
    assert trace.budget_report.included_evidence_ids == ("E1",)
    assert trace.budget_report.excluded_evidence_ids == ("E2",)




def test_answer_with_trace_applies_evidence_ordering_and_preserves_provenance() -> None:
    first_a = make_chunk(
        "a#0", "a", "First passage from source A.", source="source-a"
    )
    second_a = make_chunk(
        "a#1", "a", "Second passage from source A.", source="source-a"
    )
    first_b = make_chunk(
        "b#0", "b", "First passage from source B.", source="source-b"
    )
    duplicate_a = make_chunk(
        "a#2", "a", "First passage from source A.", source="source-a"
    )
    pipeline = DeterministicSearchPipeline(
        [first_a, second_a, first_b, duplicate_a],
        ["a#0", "a#1", "b#0", "a#2"],
    )
    provider = FakeLLMProvider(
        json.dumps({
            "status": "answer",
            "answer": "First passage from source A.",
            "citations": [{"evidence_id": "E1", "quote": "First passage from source A."}],
        })
    )
    engine, _ = make_engine(pipeline, provider)

    trace = engine.answer_with_trace(_QUERY, k=4)

    assert tuple(item.evidence_id for item in trace.retrieved_evidence.items) == (
        "E1", "E2", "E3", "E4"
    )
    assert tuple(item.evidence_id for item in trace.ordered_evidence.items) == (
        "E1", "E3", "E2"
    )
    assert tuple(item.rank for item in trace.ordered_evidence.items) == (1, 3, 2)
    assert tuple(item.evidence_id for item in trace.selected_evidence.items) == (
        "E1", "E3", "E2"
    )
    assert trace.ordering_report.input_evidence_ids == ("E1", "E2", "E3", "E4")
    assert trace.ordering_report.retained_evidence_ids == ("E1", "E3", "E2")
    assert trace.ordering_report.deduplicated_evidence_ids == ("E4",)
    assert trace.ordering_report.source_count == 2
