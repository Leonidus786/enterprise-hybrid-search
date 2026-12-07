"""Tests for Phase 4.10 evidence-linked citation validation."""

from __future__ import annotations

import pytest

from hs.chunking import Chunk
from hs.evidence import Citation, Evidence, EvidenceCollection
from hs.citation_validation import (
    CitationValidationError,
    GroundedAnswer,
    GroundedAnswerValidator,
)


def make_evidence(
    evidence_id: str = "E1",
    *,
    text: str = "Hybrid retrieval combines lexical and semantic search.",
    rank: int = 1,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        rank=rank,
        chunk=Chunk(
            chunk_id=f"doc-{rank}#0",
            doc_id=f"doc-{rank}",
            text=text,
            source=f"source-{rank}.md",
        ),
    )


def make_collection(*items: Evidence) -> EvidenceCollection:
    return EvidenceCollection(tuple(items))


_DEFAULT_CITATIONS = object()


def payload(
    answer: str = "Hybrid retrieval combines two search approaches.",
    citations=_DEFAULT_CITATIONS,
):
    if citations is _DEFAULT_CITATIONS:
        citations = [
            {"evidence_id": "E1", "quote": "lexical and semantic search"}
        ]
    return {"answer": answer, "citations": citations}


def validate(value, evidence=None):
    if evidence is None:
        evidence = make_collection(make_evidence())
    return GroundedAnswerValidator().validate(value, evidence)


def test_valid_answer_and_exact_quote_become_typed_grounded_answer():
    result = validate(payload())

    assert isinstance(result, GroundedAnswer)
    assert result.answer == "Hybrid retrieval combines two search approaches."
    assert result.citations == (
        Citation("E1", "lexical and semantic search"),
    )


def test_valid_citation_without_quote_is_supported_by_evidence_membership():
    result = validate(payload(citations=[{"evidence_id": "E1", "quote": None}]))

    assert result.citations == (Citation("E1"),)


def test_multiple_valid_citations_map_to_distinct_retrieved_evidence():
    evidence = make_collection(
        make_evidence("E1", text="Lexical retrieval uses term matching.", rank=1),
        make_evidence("E2", text="Dense retrieval uses vector similarity.", rank=2),
    )
    result = validate(
        {
            "answer": "The approaches use different retrieval signals.",
            "citations": [
                {"evidence_id": "E1", "quote": "term matching"},
                {"evidence_id": "E2", "quote": "vector similarity"},
            ],
        },
        evidence,
    )

    assert tuple(item.evidence_id for item in result.citations) == ("E1", "E2")


def test_rejects_citation_id_not_present_in_retrieved_evidence():
    with pytest.raises(CitationValidationError, match="unknown evidence_id"):
        validate(payload(citations=[{"evidence_id": "E99", "quote": None}]))


def test_rejects_citation_id_from_another_evidence_collection():
    evidence = make_collection(make_evidence("E2"))
    with pytest.raises(CitationValidationError, match="unknown evidence_id"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": None}]), evidence)


def test_rejects_quote_not_found_in_its_referenced_evidence():
    with pytest.raises(CitationValidationError, match="quote is not present"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": "unsupported passage"}]))


def test_quote_is_checked_against_the_specific_cited_evidence_not_other_sources():
    evidence = make_collection(
        make_evidence("E1", text="First document says lexical search.", rank=1),
        make_evidence("E2", text="Second document says dense search.", rank=2),
    )
    with pytest.raises(CitationValidationError, match="quote is not present"):
        validate(
            {
                "answer": "The answer.",
                "citations": [{"evidence_id": "E1", "quote": "dense search"}],
            },
            evidence,
        )


def test_quote_matching_is_exact_and_case_sensitive():
    with pytest.raises(CitationValidationError, match="quote is not present"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": "Lexical and semantic search"}]))


def test_quote_matching_does_not_normalize_whitespace():
    with pytest.raises(CitationValidationError, match="quote is not present"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": "lexical  and semantic search"}]))


def test_accepts_exact_unicode_quote():
    evidence = make_collection(make_evidence("E1", text="Résumé retrieval supports 東京 documents."))
    result = validate(
        {
            "answer": "The source discusses multilingual retrieval.",
            "citations": [{"evidence_id": "E1", "quote": "Résumé retrieval supports 東京"}],
        },
        evidence,
    )
    assert result.citations[0].quote == "Résumé retrieval supports 東京"


def test_rejects_nonempty_answer_without_any_citations():
    with pytest.raises(CitationValidationError, match="at least one citation"):
        validate(payload(citations=[]))


def test_rejects_duplicate_citation_ids():
    with pytest.raises(CitationValidationError, match="duplicate citation"):
        validate(
            payload(
                citations=[
                    {"evidence_id": "E1", "quote": None},
                    {"evidence_id": "E1", "quote": "lexical"},
                ]
            )
        )


@pytest.mark.parametrize("answer", ["", " ", "\t\n"])
def test_rejects_empty_or_blank_answer(answer):
    with pytest.raises(CitationValidationError, match="answer must be non-empty"):
        validate(payload(answer=answer))


@pytest.mark.parametrize("answer", [None, 1, [], {}])
def test_rejects_non_string_answer(answer):
    with pytest.raises(CitationValidationError, match="answer must be a string"):
        validate(payload(answer=answer))


def test_rejects_missing_answer_field():
    with pytest.raises(CitationValidationError, match="answer"):
        validate({"citations": [{"evidence_id": "E1", "quote": None}]})


def test_rejects_missing_citations_field():
    with pytest.raises(CitationValidationError, match="citations"):
        validate({"answer": "An answer without citations."})


@pytest.mark.parametrize("citations", [None, "E1", "not-an-array", {"evidence_id": "E1"}, 3])
def test_rejects_non_sequence_citations(citations):
    with pytest.raises(CitationValidationError, match="citations must be a sequence"):
        validate(payload(citations=citations))


@pytest.mark.parametrize("citation", [None, "E1", 1, [], object()])
def test_rejects_non_mapping_citation_items(citation):
    with pytest.raises(CitationValidationError, match="citation item must be"):
        validate(payload(citations=[citation]))


def test_rejects_citation_missing_evidence_id():
    with pytest.raises(CitationValidationError, match="evidence_id"):
        validate(payload(citations=[{"quote": "lexical"}]))


@pytest.mark.parametrize("evidence_id", [None, 1, "", " "])
def test_rejects_invalid_evidence_id(evidence_id):
    with pytest.raises(CitationValidationError, match="evidence_id"):
        validate(payload(citations=[{"evidence_id": evidence_id, "quote": None}]))


@pytest.mark.parametrize("quote", [1, [], {}, ""])
def test_rejects_invalid_quote_type_or_empty_quote(quote):
    with pytest.raises(CitationValidationError, match="quote"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": quote}]))


def test_rejects_unexpected_top_level_fields():
    value = payload()
    value["debug"] = "unexpected"
    with pytest.raises(CitationValidationError, match="unsupported field"):
        validate(value)


def test_rejects_unexpected_citation_fields():
    with pytest.raises(CitationValidationError, match="unsupported field"):
        validate(payload(citations=[{"evidence_id": "E1", "quote": None, "source": "fake"}]))


def test_rejects_non_mapping_payload():
    with pytest.raises(CitationValidationError, match="mapping"):
        validate(["not", "a", "mapping"])


def test_rejects_empty_evidence_collection_for_nonempty_answer():
    with pytest.raises(CitationValidationError, match="unknown evidence_id"):
        validate(payload(), EvidenceCollection(()))


def test_validator_does_not_mutate_payload_or_evidence():
    value = payload()
    evidence = make_collection(make_evidence())
    original_value = {key: list(item) if key == "citations" else item for key, item in value.items()}
    original_items = evidence.items

    validate(value, evidence)

    assert value == original_value
    assert evidence.items is original_items


def test_validator_rejects_non_evidence_collection():
    with pytest.raises(CitationValidationError, match="EvidenceCollection"):
        GroundedAnswerValidator().validate(payload(), None)


def test_validator_accepts_typed_citation_objects_in_payload():
    result = validate(payload(citations=[Citation("E1", "lexical and semantic search")]))
    assert result.citations == (Citation("E1", "lexical and semantic search"),)
