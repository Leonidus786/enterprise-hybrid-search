"""Provider-neutral prompt token budgeting and GPT-OSS Harmony counting."""
from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .evidence import Evidence, EvidenceCollection
from .llm import LLMMessage


@runtime_checkable
class TokenCounter(Protocol):
    """Counts tokens for a complete provider-neutral message sequence."""

    def count_messages(self, messages: Sequence[LLMMessage]) -> int:
        """Return the number of input tokens represented by the messages."""
        ...


class GPTOSSHarmonyTokenCounter:
    """Count GPT-OSS prompt tokens using OpenAI's Harmony renderer.

    The optional ``openai-harmony`` package is imported only when this adapter
    is constructed. By default, ``developer`` maps to ``system`` to match the
    current Groq adapter's role translation.
    """

    def __init__(self, *, developer_role: str = "system") -> None:
        if developer_role not in ("system", "developer"):
            raise ValueError("developer_role must be 'system' or 'developer'")
        try:
            harmony = importlib.import_module("openai_harmony")
        except ImportError as exc:
            raise ImportError(
                "GPT-OSS token counting requires the optional 'openai-harmony' "
                "package; install it with `uv sync --extra rag`."
            ) from exc

        try:
            encoding_name = harmony.HarmonyEncodingName.HARMONY_GPT_OSS
            self._encoding = harmony.load_harmony_encoding(encoding_name)
            self._role_enum = harmony.Role
            self._conversation_type = harmony.Conversation
            self._author_type = harmony.Author
            self._message_type = harmony.Message
            self._text_content_type = harmony.TextContent
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Installed openai-harmony package does not expose the expected "
                "GPT-OSS rendering API."
            ) from exc
        self._developer_role = developer_role

    def count_messages(self, messages: Sequence[LLMMessage]) -> int:
        """Render the complete conversation, including the assistant prefix."""
        if isinstance(messages, (str, bytes)):
            raise TypeError("messages must contain LLMMessage instances")
        try:
            normalized = tuple(messages)
        except TypeError as exc:
            raise TypeError("messages must be an iterable of LLMMessage instances") from exc
        if not normalized:
            raise ValueError("messages must contain at least one LLMMessage")
        if any(not isinstance(message, LLMMessage) for message in normalized):
            raise TypeError("messages must contain only LLMMessage instances")

        native_messages = []
        for message in normalized:
            role_name = message.role
            if role_name == "developer":
                role_name = self._developer_role
            try:
                role = getattr(self._role_enum, role_name.upper())
            except AttributeError as exc:
                raise ValueError(
                    f"unsupported Harmony message role: {role_name!r}"
                ) from exc
            native_messages.append(
                self._message_type(
                    author=self._author_type(role=role),
                    content=[self._text_content_type(text=message.content)],
                )
            )

        conversation = self._conversation_type.from_messages(native_messages)
        tokens = self._encoding.render_conversation_for_completion(
            conversation, self._role_enum.ASSISTANT
        )
        try:
            return len(tokens)
        except TypeError as exc:
            raise TypeError("Harmony renderer must return a sized token sequence") from exc


@dataclass(frozen=True, slots=True)
class TokenBudget:
    """Context-window limits for one model request."""

    context_window_tokens: int
    max_output_tokens: int
    safety_margin_tokens: int = 0

    def __post_init__(self) -> None:
        _require_integer(
            "context_window_tokens", self.context_window_tokens, minimum=1
        )
        _require_integer("max_output_tokens", self.max_output_tokens, minimum=1)
        _require_integer("safety_margin_tokens", self.safety_margin_tokens, minimum=0)
        if (
            self.max_output_tokens + self.safety_margin_tokens
            >= self.context_window_tokens
        ):
            raise ValueError(
                "max_output_tokens and safety_margin_tokens must leave input capacity "
                "inside the context window"
            )

    @property
    def available_input_tokens(self) -> int:
        return (
            self.context_window_tokens
            - self.max_output_tokens
            - self.safety_margin_tokens
        )


def _require_integer(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


class TokenBudgetExceededError(ValueError):
    """Raised when the fixed prompt cannot fit within the available input budget."""


@dataclass(frozen=True, slots=True)
class TokenBudgetReport:
    included_evidence_ids: tuple[str, ...]
    excluded_evidence_ids: tuple[str, ...]
    estimated_prompt_tokens: int
    total_reserved_tokens: int
    remaining_context_tokens: int


@dataclass(frozen=True, slots=True)
class TokenBudgetResult:
    evidence: EvidenceCollection
    report: TokenBudgetReport


class TokenBudgetManager:
    """Greedily fit a retrieval-ordered prefix of complete evidence items."""

    def __init__(self, counter: TokenCounter) -> None:
        if not callable(getattr(counter, "count_messages", None)):
            raise TypeError("counter must provide a callable count_messages method")
        self._counter = counter

    def fit(
        self,
        evidence: EvidenceCollection,
        *,
        budget: TokenBudget,
        messages_for_evidence,
    ) -> TokenBudgetResult:
        if not isinstance(evidence, EvidenceCollection):
            raise TypeError("evidence must be an EvidenceCollection")
        if not isinstance(budget, TokenBudget):
            raise TypeError("budget must be a TokenBudget")
        if not callable(messages_for_evidence):
            raise TypeError("messages_for_evidence must be callable")

        included: list[Evidence] = []
        all_items = evidence.items
        empty_collection = EvidenceCollection(())
        fixed_messages = self._render(messages_for_evidence, empty_collection)
        fixed_count = self._count(fixed_messages)
        if fixed_count > budget.available_input_tokens:
            raise TokenBudgetExceededError(
                "fixed prompt exceeds available input token budget"
            )

        estimated_prompt_tokens = fixed_count
        excluded: tuple[Evidence, ...] = ()
        for index, item in enumerate(all_items):
            candidate_items = (*included, item)
            candidate_collection = EvidenceCollection(candidate_items)
            candidate_messages = self._render(messages_for_evidence, candidate_collection)
            candidate_count = self._count(candidate_messages)
            if candidate_count > budget.available_input_tokens:
                excluded = all_items[index:]
                break
            included.append(item)
            estimated_prompt_tokens = candidate_count

        selected = EvidenceCollection(tuple(included))
        total_reserved = (
            estimated_prompt_tokens
            + budget.max_output_tokens
            + budget.safety_margin_tokens
        )
        report = TokenBudgetReport(
            included_evidence_ids=tuple(item.evidence_id for item in included),
            excluded_evidence_ids=tuple(item.evidence_id for item in excluded),
            estimated_prompt_tokens=estimated_prompt_tokens,
            total_reserved_tokens=total_reserved,
            remaining_context_tokens=budget.context_window_tokens - total_reserved,
        )
        return TokenBudgetResult(evidence=selected, report=report)

    @staticmethod
    def _render(
        messages_for_evidence, evidence: EvidenceCollection
    ) -> tuple[LLMMessage, ...]:
        rendered = messages_for_evidence(evidence)
        if isinstance(rendered, (str, bytes)):
            raise TypeError("messages_for_evidence must return LLMMessage instances")
        try:
            messages = tuple(rendered)
        except TypeError as exc:
            raise TypeError(
                "messages_for_evidence must return LLMMessage instances"
            ) from exc
        if any(not isinstance(message, LLMMessage) for message in messages):
            raise TypeError("messages_for_evidence must return only LLMMessage instances")
        return messages

    def _count(self, messages: tuple[LLMMessage, ...]) -> int:
        count = self._counter.count_messages(messages)
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("token count must be a non-negative integer")
        if count < 0:
            raise ValueError("token count must be a non-negative integer")
        return count
