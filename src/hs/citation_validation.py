"""Validate model-generated answers against the evidence actually supplied.

This module operates on parsed Python data. JSON decoding and provider-response
normalization are handled by the LLM response boundary (Phase 4.12).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .evidence import Citation, EvidenceCollection


class CitationValidationError(ValueError):
    """Raised when an answer or citation is not linked to supplied evidence."""


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    """A non-empty answer with citations validated against a specific evidence set."""

    answer: str
    citations: tuple[Citation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")
        if not self.answer.strip():
            raise ValueError("answer must be a non-empty string")
        try:
            citations = tuple(self.citations)
        except TypeError as exc:
            raise TypeError("citations must be an iterable of Citation instances") from exc
        if not citations:
            raise ValueError("grounded answer must contain at least one citation")
        if any(not isinstance(item, Citation) for item in citations):
            raise TypeError("citations must contain only Citation instances")
        evidence_ids = [item.evidence_id for item in citations]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("duplicate citation evidence_id")
        object.__setattr__(self, "citations", citations)


class GroundedAnswerValidator:
    """Validate answer shape, evidence membership and exact quote support."""

    _TOP_LEVEL_FIELDS = frozenset({"answer", "citations"})
    _CITATION_FIELDS = frozenset({"evidence_id", "quote"})

    def validate(
        self,
        payload: object,
        evidence: EvidenceCollection,
    ) -> GroundedAnswer:
        """Validate parsed model output and return a typed grounded answer.

        Every non-empty answer must cite at least one item in ``evidence``.
        A quote, when supplied, must occur as an exact, case-sensitive
        substring of the particular evidence item named by its ID.
        """
        if not isinstance(evidence, EvidenceCollection):
            raise CitationValidationError("evidence must be an EvidenceCollection")
        if not isinstance(payload, Mapping):
            raise CitationValidationError("answer payload must be a mapping")

        if "answer" not in payload:
            raise CitationValidationError("payload is missing answer")
        if "citations" not in payload:
            raise CitationValidationError("payload is missing citations")

        unsupported_fields = set(payload) - self._TOP_LEVEL_FIELDS
        if unsupported_fields:
            names = ", ".join(sorted(str(name) for name in unsupported_fields))
            raise CitationValidationError(
                f"payload contains unsupported field(s): {names}"
            )

        answer = payload["answer"]
        if not isinstance(answer, str):
            raise CitationValidationError("answer must be a string")
        if not answer.strip():
            raise CitationValidationError("answer must be non-empty")
        try:
            answer.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise CitationValidationError("answer must contain valid Unicode") from exc

        raw_citations = payload["citations"]
        if (
            isinstance(raw_citations, (str, bytes, bytearray, Mapping))
            or not isinstance(raw_citations, Sequence)
        ):
            raise CitationValidationError("citations must be a sequence")
        if not raw_citations:
            raise CitationValidationError(
                "non-empty answer requires at least one citation"
            )

        evidence_by_id = {item.evidence_id: item for item in evidence.items}
        validated: list[Citation] = []
        seen_evidence_ids: set[str] = set()

        for raw_citation in raw_citations:
            citation = self._coerce_citation(raw_citation)
            evidence_id = citation.evidence_id

            if evidence_id in seen_evidence_ids:
                raise CitationValidationError(
                    f"duplicate citation: {evidence_id!r}"
                )
            seen_evidence_ids.add(evidence_id)

            cited_evidence = evidence_by_id.get(evidence_id)
            if cited_evidence is None:
                raise CitationValidationError(
                    f"unknown evidence_id: {evidence_id!r}"
                )

            if citation.quote is not None and citation.quote not in cited_evidence.text:
                raise CitationValidationError(
                    f"quote is not present in cited evidence {evidence_id!r}"
                )
            validated.append(citation)

        return GroundedAnswer(answer=answer, citations=tuple(validated))

    def _coerce_citation(self, value: object) -> Citation:
        if isinstance(value, Citation):
            return value
        if not isinstance(value, Mapping):
            raise CitationValidationError(
                "citation item must be a mapping or Citation"
            )

        unsupported_fields = set(value) - self._CITATION_FIELDS
        if unsupported_fields:
            names = ", ".join(sorted(str(name) for name in unsupported_fields))
            raise CitationValidationError(
                f"citation contains unsupported field(s): {names}"
            )
        if "evidence_id" not in value:
            raise CitationValidationError("citation is missing evidence_id")

        evidence_id = value["evidence_id"]
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise CitationValidationError(
                "citation evidence_id must be a non-empty string"
            )

        quote = value.get("quote")
        if quote is not None and (
            not isinstance(quote, str) or not quote.strip()
        ):
            raise CitationValidationError(
                "citation quote must be a non-empty string or None"
            )
        try:
            return Citation(evidence_id=evidence_id, quote=quote)
        except (TypeError, ValueError) as exc:
            raise CitationValidationError(f"invalid citation: {exc}") from exc
