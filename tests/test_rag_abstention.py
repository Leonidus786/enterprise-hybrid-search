"""Tests for Phase 4.11 typed abstention and zero-evidence short-circuiting."""

from __future__ import annotations

import json

import pytest

from hs.chunking import Chunk
from hs.citation_validation import (
    CitationValidationError,
    GroundedAnswer,
)
from hs.evidence import Evidence, EvidenceCollection
from hs.llm_fake import FakeLLMProvider
from hs.prompting import GroundedAnswerPromptBuilder
from hs.rag import (
    Abstention,
    AbstentionReason,
    GroundedRAGEngine,
    RAGResponseValidationError,
    RAGResponseValidator,
)
from hs.token_budget import TokenBudget, TokenBudgetManager


_QUERY = "What does the source say about hybrid retrieval?"


def make_evidence(
    evidence_id: str = "E1",
    *,
    text: str = "Hybrid retrieval combines lexical and semantic search.",
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        rank=1,
        chunk=Chunk(
            chunk_id="doc-1#0",
            doc_id="doc-1",
            text=text,
            source="handbook/retrieval.md",
            title="Retrieval handbook",
        ),
    )


def make_collection(*items: Evidence) -> EvidenceCollection:
    return EvidenceCollection(tuple(items))


class StaticContextBuilder:
    def __init__(self, evidence: EvidenceCollection) -> None:
        self.evidence = evidence
        self.calls: list[tuple[str, str, int]] = []

    def build(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        k: int = 10,
    ) -> EvidenceCollection:
        self.calls.append((query, mode, k))
        return self.evidence


class CharacterTokenCounter:
    """Deterministic test counter; not a production tokenizer."""

    def count_messages(self, messages) -> int:
        return sum(len(message.content) for message in messages)


class BudgetManagerMustNotBeCalled:
    def fit(self, *args, **kwargs):
        raise AssertionError("empty retrieved evidence must short-circuit before budgeting")


def make_engine(
    evidence: EvidenceCollection,
    provider: FakeLLMProvider,
    *,
    budget: TokenBudget | None = None,
    budget_manager=None,
):
    prompt_builder = GroundedAnswerPromptBuilder()
    counter = CharacterTokenCounter()
    if budget is None:
        budget = TokenBudget(
            context_window_tokens=200_000,
            max_output_tokens=2_048,
            safety_margin_tokens=128,
        )
    if budget_manager is None:
        budget_manager = TokenBudgetManager(counter)
    context_builder = StaticContextBuilder(evidence)
    engine = GroundedRAGEngine(
        provider=provider,
        context_builder=context_builder,
        prompt_builder=prompt_builder,
        token_budget_manager=budget_manager,
        token_budget=budget,
        response_validator=RAGResponseValidator(),
    )
    return engine, context_builder, prompt_builder, counter


def test_prompt_declares_discriminated_answer_and_abstention_shapes() -> None:
    messages = GroundedAnswerPromptBuilder().build(
        _QUERY, make_collection(make_evidence())
    )
    system = messages[0].content

    assert '"status": "answer"' in system
    assert '"status": "abstain"' in system
    assert '"reason": "insufficient_evidence"' in system
    assert '"evidence_id"' in system
    assert '"citations"' in system


def test_abstention_reason_values_are_explicit_and_stable() -> None:
    assert AbstentionReason.NO_RETRIEVED_EVIDENCE.value == "no_retrieved_evidence"
    assert (
        AbstentionReason.NO_EVIDENCE_WITHIN_TOKEN_BUDGET.value
        == "no_evidence_within_token_budget"
    )
    assert AbstentionReason.INSUFFICIENT_EVIDENCE.value == "insufficient_evidence"


def test_abstention_requires_a_typed_reason() -> None:
    result = Abstention(AbstentionReason.INSUFFICIENT_EVIDENCE)

    assert result.reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    with pytest.raises((TypeError, ValueError)):
        Abstention("unknown_reason")


def test_response_validator_accepts_model_declared_insufficient_evidence() -> None:
    evidence = make_collection(make_evidence())

    result = RAGResponseValidator().validate(
        {"status": "abstain", "reason": "insufficient_evidence"},
        evidence,
    )

    assert result == Abstention(AbstentionReason.INSUFFICIENT_EVIDENCE)


def test_response_validator_accepts_answer_and_preserves_citation_validation() -> None:
    evidence = make_collection(make_evidence())
    payload = {
        "status": "answer",
        "answer": "Hybrid retrieval combines lexical and semantic search.",
        "citations": [
            {"evidence_id": "E1", "quote": "lexical and semantic search"}
        ],
    }

    result = RAGResponseValidator().validate(payload, evidence)

    assert isinstance(result, GroundedAnswer)
    assert result.citations[0].evidence_id == "E1"


def test_response_validator_rejects_unknown_status() -> None:
    with pytest.raises(RAGResponseValidationError, match="status"):
        RAGResponseValidator().validate(
            {"status": "maybe", "reason": "insufficient_evidence"},
            make_collection(make_evidence()),
        )


@pytest.mark.parametrize(
    "reason",
    ["unknown_reason", "no_retrieved_evidence", "no_evidence_within_token_budget"],
)
def test_model_cannot_claim_unknown_or_orchestrator_owned_abstention_reasons(
    reason: str,
) -> None:
    with pytest.raises(RAGResponseValidationError, match="reason"):
        RAGResponseValidator().validate(
            {"status": "abstain", "reason": reason},
            make_collection(make_evidence()),
        )


def test_response_validator_rejects_extra_fields_on_abstention() -> None:
    with pytest.raises(RAGResponseValidationError, match="field"):
        RAGResponseValidator().validate(
            {
                "status": "abstain",
                "reason": "insufficient_evidence",
                "answer": "An unsupported answer",
                "citations": [],
            },
            make_collection(make_evidence()),
        )


def test_response_validator_does_not_weaken_grounded_answer_citation_requirement() -> None:
    with pytest.raises(CitationValidationError, match="at least one citation"):
        RAGResponseValidator().validate(
            {
                "status": "answer",
                "answer": "An uncited answer.",
                "citations": [],
            },
            make_collection(make_evidence()),
        )


def test_empty_retrieved_evidence_abstains_before_budgeting_or_provider_call() -> None:
    provider = FakeLLMProvider('{"status":"abstain","reason":"insufficient_evidence"}')
    engine, context_builder, _, _ = make_engine(
        EvidenceCollection(()),
        provider,
        budget_manager=BudgetManagerMustNotBeCalled(),
    )

    result = engine.answer(_QUERY)

    assert result == Abstention(AbstentionReason.NO_RETRIEVED_EVIDENCE)
    assert context_builder.calls == [(_QUERY, "hybrid", 10)]
    assert provider.requests == []
    assert provider.remaining_responses == 1


def test_empty_evidence_after_token_budget_abstains_without_provider_call() -> None:
    evidence = make_collection(make_evidence(text="A long evidence passage. " * 30))
    provider = FakeLLMProvider('{"status":"answer","answer":"x","citations":[]}')
    prompt_builder = GroundedAnswerPromptBuilder()
    counter = CharacterTokenCounter()
    fixed_prompt_tokens = counter.count_messages(
        prompt_builder.build(_QUERY, EvidenceCollection(()))
    )
    budget = TokenBudget(
        context_window_tokens=fixed_prompt_tokens + 20,
        max_output_tokens=10,
        safety_margin_tokens=10,
    )
    engine, _, _, _ = make_engine(
        evidence,
        provider,
        budget=budget,
        budget_manager=TokenBudgetManager(counter),
    )

    result = engine.answer(_QUERY)

    assert result == Abstention(AbstentionReason.NO_EVIDENCE_WITHIN_TOKEN_BUDGET)
    assert provider.requests == []
    assert provider.remaining_responses == 1


def test_nonempty_evidence_can_produce_model_declared_abstention() -> None:
    provider = FakeLLMProvider(
        json.dumps({"status": "abstain", "reason": "insufficient_evidence"})
    )
    engine, _, _, _ = make_engine(make_collection(make_evidence()), provider)

    result = engine.answer(_QUERY)

    assert result == Abstention(AbstentionReason.INSUFFICIENT_EVIDENCE)
    assert len(provider.requests) == 1


def test_supported_model_answer_returns_grounded_answer() -> None:
    provider = FakeLLMProvider(
        json.dumps(
            {
                "status": "answer",
                "answer": "Hybrid retrieval combines lexical and semantic search.",
                "citations": [
                    {"evidence_id": "E1", "quote": "lexical and semantic search"}
                ],
            }
        )
    )
    evidence = make_collection(make_evidence())
    engine, _, prompt_builder, _ = make_engine(evidence, provider)

    result = engine.answer(_QUERY)

    assert isinstance(result, GroundedAnswer)
    assert result.answer == "Hybrid retrieval combines lexical and semantic search."
    assert provider.requests[0].messages == prompt_builder.build(_QUERY, evidence)
