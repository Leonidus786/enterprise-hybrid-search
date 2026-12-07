"""Tests for provider-neutral prompt token budgeting and GPT-OSS counting."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from hs.chunking import Chunk
from hs.evidence import Evidence, EvidenceCollection
from hs.llm import LLMMessage
from hs.token_budget import (
    GPTOSSHarmonyTokenCounter,
    TokenBudget,
    TokenBudgetExceededError,
    TokenBudgetManager,
)


class CharacterTokenCounter:
    """Deterministic fake counter; one character represents one test token."""

    def count_messages(self, messages: Sequence[LLMMessage]) -> int:
        return sum(len(message.content) for message in messages)


class InvalidTokenCounter:
    def __init__(self, result):
        self.result = result

    def count_messages(self, messages):
        return self.result


class ExplodingTokenCounter:
    def count_messages(self, messages):
        raise RuntimeError("counter failed")


def _evidence(texts: tuple[str, ...] = ("alpha evidence", "beta evidence", "gamma evidence")) -> EvidenceCollection:
    return EvidenceCollection(
        tuple(
            Evidence(
                evidence_id=f"E{index}",
                rank=index,
                chunk=Chunk(f"doc-{index}#0", f"doc-{index}", text),
            )
            for index, text in enumerate(texts, start=1)
        )
    )


def _render_messages(evidence: EvidenceCollection) -> tuple[LLMMessage, ...]:
    evidence_text = "\n".join(
        f"[{item.evidence_id}] {item.text}" for item in evidence.items
    )
    return (
        LLMMessage("system", "Answer using supplied evidence only."),
        LLMMessage("user", f"Question: what is known?\nEvidence:\n{evidence_text}"),
    )


def _manager(counter=None) -> TokenBudgetManager:
    return TokenBudgetManager(counter or CharacterTokenCounter())


def test_token_budget_computes_available_input_tokens() -> None:
    budget = TokenBudget(
        context_window_tokens=1000,
        max_output_tokens=200,
        safety_margin_tokens=50,
    )
    assert budget.available_input_tokens == 750


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_window_tokens": 0, "max_output_tokens": 1},
        {"context_window_tokens": -1, "max_output_tokens": 1},
        {"context_window_tokens": True, "max_output_tokens": 1},
        {"context_window_tokens": 100, "max_output_tokens": 0},
        {"context_window_tokens": 100, "max_output_tokens": -1},
        {"context_window_tokens": 100, "max_output_tokens": True},
        {"context_window_tokens": 100, "max_output_tokens": 10, "safety_margin_tokens": -1},
        {"context_window_tokens": 100, "max_output_tokens": 10, "safety_margin_tokens": True},
    ],
)
def test_token_budget_rejects_invalid_integer_configuration(kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        TokenBudget(**kwargs)


def test_token_budget_rejects_output_and_margin_that_consume_context() -> None:
    with pytest.raises(ValueError, match="context window"):
        TokenBudget(
            context_window_tokens=100,
            max_output_tokens=80,
            safety_margin_tokens=20,
        )


def test_token_budget_allows_zero_safety_margin() -> None:
    budget = TokenBudget(
        context_window_tokens=100,
        max_output_tokens=25,
        safety_margin_tokens=0,
    )
    assert budget.available_input_tokens == 75


def test_manager_includes_all_evidence_when_complete_prompt_fits() -> None:
    evidence = _evidence(("alpha", "beta"))
    manager = _manager()
    budget = TokenBudget(1000, 100, 25)

    result = manager.fit(
        evidence,
        budget=budget,
        messages_for_evidence=_render_messages,
    )

    assert result.evidence.items == evidence.items
    assert result.report.included_evidence_ids == ("E1", "E2")
    assert result.report.excluded_evidence_ids == ()
    assert result.report.estimated_prompt_tokens == sum(
        len(message.content) for message in _render_messages(evidence)
    )
    assert result.report.total_reserved_tokens == (
        result.report.estimated_prompt_tokens + 100 + 25
    )


def test_manager_respects_exact_input_budget_boundary() -> None:
    evidence = _evidence(("one",))
    counter = CharacterTokenCounter()
    prompt_tokens = counter.count_messages(_render_messages(evidence))
    budget = TokenBudget(
        context_window_tokens=prompt_tokens + 50 + 10,
        max_output_tokens=50,
        safety_margin_tokens=10,
    )

    result = _manager(counter).fit(
        evidence,
        budget=budget,
        messages_for_evidence=_render_messages,
    )

    assert result.evidence.items == evidence.items
    assert result.report.estimated_prompt_tokens == prompt_tokens
    assert result.report.total_reserved_tokens == budget.context_window_tokens
    assert result.report.remaining_context_tokens == 0


def test_manager_excludes_first_item_that_exceeds_budget_and_all_following_items() -> None:
    evidence = _evidence(("short", "this second evidence item is much longer", "tiny"))
    counter = CharacterTokenCounter()
    first_prompt_tokens = counter.count_messages(
        _render_messages(EvidenceCollection((evidence.items[0],)))
    )
    budget = TokenBudget(
        context_window_tokens=first_prompt_tokens + 40 + 5,
        max_output_tokens=40,
        safety_margin_tokens=5,
    )

    result = _manager(counter).fit(
        evidence,
        budget=budget,
        messages_for_evidence=_render_messages,
    )

    assert result.evidence.items == (evidence.items[0],)
    assert result.report.included_evidence_ids == ("E1",)
    assert result.report.excluded_evidence_ids == ("E2", "E3")
    assert result.report.estimated_prompt_tokens <= budget.available_input_tokens


def test_manager_returns_empty_evidence_when_first_item_cannot_fit() -> None:
    evidence = _evidence(("this evidence cannot fit",))
    counter = CharacterTokenCounter()
    empty_prompt_tokens = counter.count_messages(_render_messages(EvidenceCollection(())))
    budget = TokenBudget(
        context_window_tokens=empty_prompt_tokens + 10 + 4,
        max_output_tokens=10,
        safety_margin_tokens=4,
    )

    result = _manager(counter).fit(
        evidence,
        budget=budget,
        messages_for_evidence=_render_messages,
    )

    assert result.evidence.items == ()
    assert result.report.included_evidence_ids == ()
    assert result.report.excluded_evidence_ids == ("E1",)
    assert result.report.estimated_prompt_tokens == empty_prompt_tokens


def test_manager_supports_empty_input_collection() -> None:
    result = _manager().fit(
        EvidenceCollection(()),
        budget=TokenBudget(500, 100, 20),
        messages_for_evidence=_render_messages,
    )
    assert result.evidence.items == ()
    assert result.report.included_evidence_ids == ()
    assert result.report.excluded_evidence_ids == ()


def test_manager_fails_when_fixed_prompt_exceeds_input_budget() -> None:
    evidence = _evidence(())
    with pytest.raises(TokenBudgetExceededError, match="fixed prompt"):
        _manager().fit(
            evidence,
            budget=TokenBudget(50, 20, 10),
            messages_for_evidence=_render_messages,
        )


def test_manager_preserves_original_evidence_order_and_objects() -> None:
    evidence = _evidence(("first", "second", "third"))
    result = _manager().fit(
        evidence,
        budget=TokenBudget(1000, 100, 20),
        messages_for_evidence=_render_messages,
    )
    assert [item.evidence_id for item in result.evidence.items] == ["E1", "E2", "E3"]
    assert all(actual is expected for actual, expected in zip(result.evidence.items, evidence.items))


def test_manager_does_not_mutate_input_collection() -> None:
    evidence = _evidence(("alpha", "beta"))
    original_items = evidence.items
    _manager().fit(
        evidence,
        budget=TokenBudget(1000, 100, 20),
        messages_for_evidence=_render_messages,
    )
    assert evidence.items is original_items


@pytest.mark.parametrize("bad_evidence", [None, (), [], "E1", object()])
def test_manager_requires_evidence_collection(bad_evidence) -> None:
    with pytest.raises(TypeError, match="EvidenceCollection"):
        _manager().fit(
            bad_evidence,
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=_render_messages,
        )


def test_manager_requires_token_budget() -> None:
    with pytest.raises(TypeError, match="TokenBudget"):
        _manager().fit(
            _evidence(()),
            budget=None,
            messages_for_evidence=_render_messages,
        )


def test_manager_requires_callable_message_renderer() -> None:
    with pytest.raises(TypeError, match="messages_for_evidence"):
        _manager().fit(
            _evidence(()),
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=None,
        )


@pytest.mark.parametrize("bad_messages", [None, "not messages", ["text"], [object()]])
def test_manager_rejects_invalid_renderer_output(bad_messages) -> None:
    with pytest.raises(TypeError, match="LLMMessage"):
        _manager().fit(
            _evidence(()),
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=lambda _: bad_messages,
        )


@pytest.mark.parametrize("invalid_count", [True, -1, 1.5, "10", None])
def test_manager_rejects_invalid_token_counter_results(invalid_count) -> None:
    manager = _manager(InvalidTokenCounter(invalid_count))
    with pytest.raises((TypeError, ValueError), match="token count"):
        manager.fit(
            _evidence(()),
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=_render_messages,
        )


def test_manager_propagates_token_counter_errors() -> None:
    with pytest.raises(RuntimeError, match="counter failed"):
        _manager(ExplodingTokenCounter()).fit(
            _evidence(()),
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=_render_messages,
        )


def test_manager_propagates_renderer_errors() -> None:
    def broken_renderer(_):
        raise RuntimeError("renderer failed")

    with pytest.raises(RuntimeError, match="renderer failed"):
        _manager().fit(
            _evidence(()),
            budget=TokenBudget(1000, 100, 20),
            messages_for_evidence=broken_renderer,
        )


def test_report_remaining_context_tokens_include_output_and_safety_reserves() -> None:
    result = _manager().fit(
        _evidence(("alpha",)),
        budget=TokenBudget(1000, 200, 50),
        messages_for_evidence=_render_messages,
    )
    assert result.report.remaining_context_tokens == (
        1000 - result.report.estimated_prompt_tokens - 200 - 50
    )


def test_gpt_oss_counter_maps_developer_role_to_system_by_default() -> None:
    pytest.importorskip("openai_harmony")
    counter = GPTOSSHarmonyTokenCounter()
    developer_messages = (
        LLMMessage("developer", "Follow these instructions."),
        LLMMessage("user", "What is the answer?"),
    )
    system_messages = (
        LLMMessage("system", "Follow these instructions."),
        LLMMessage("user", "What is the answer?"),
    )
    assert counter.count_messages(developer_messages) == counter.count_messages(system_messages)


def test_gpt_oss_counter_can_preserve_developer_role_when_configured() -> None:
    pytest.importorskip("openai_harmony")
    counter = GPTOSSHarmonyTokenCounter(developer_role="developer")
    messages = (
        LLMMessage("developer", "Follow these instructions."),
        LLMMessage("user", "What is the answer?"),
    )
    count = counter.count_messages(messages)
    assert isinstance(count, int)
    assert count > 0


def test_gpt_oss_counter_counts_complete_conversation_deterministically() -> None:
    pytest.importorskip("openai_harmony")
    counter = GPTOSSHarmonyTokenCounter()
    messages = (
        LLMMessage("system", "Answer only from supplied evidence."),
        LLMMessage("user", "Question: What is hybrid search? Evidence: E1 is..."),
    )
    first = counter.count_messages(messages)
    second = counter.count_messages(messages)
    assert isinstance(first, int)
    assert first > 0
    assert first == second


def test_gpt_oss_counter_rejects_empty_or_invalid_messages() -> None:
    pytest.importorskip("openai_harmony")
    counter = GPTOSSHarmonyTokenCounter()
    with pytest.raises(ValueError, match="at least one"):
        counter.count_messages(())
    with pytest.raises(TypeError, match="LLMMessage"):
        counter.count_messages(("not a message",))


def test_gpt_oss_counter_rejects_invalid_developer_role_setting() -> None:
    with pytest.raises(ValueError, match="developer_role"):
        GPTOSSHarmonyTokenCounter(developer_role="user")


def test_manager_requires_counter_with_count_messages() -> None:
    with pytest.raises(TypeError, match="count_messages"):
        TokenBudgetManager(object())
