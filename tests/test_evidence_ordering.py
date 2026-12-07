"""Tests for Phase 4.8 source deduplication and evidence ordering."""

import pytest

from hs.chunking import Chunk
from hs.evidence import Evidence, EvidenceCollection
from hs.evidence_ordering import (
    EvidenceOrderer,
    EvidenceOrderingReport,
    EvidenceOrderingResult,
)


def make_evidence(
    evidence_id,
    rank,
    chunk_id,
    doc_id,
    text,
    *,
    source=None,
    title=None,
    metadata=None,
):
    chunk = Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        source=source,
        title=title,
        metadata={} if metadata is None else metadata,
    )
    return Evidence(evidence_id=evidence_id, rank=rank, chunk=chunk)


def ids(collection):
    return tuple(item.evidence_id for item in collection.items)


def test_orderer_returns_result_and_report_for_empty_collection():
    result = EvidenceOrderer().order(EvidenceCollection(()))

    assert isinstance(result, EvidenceOrderingResult)
    assert result.evidence.items == ()
    assert isinstance(result.report, EvidenceOrderingReport)
    assert result.report.input_evidence_ids == ()
    assert result.report.retained_evidence_ids == ()
    assert result.report.deduplicated_evidence_ids == ()
    assert result.report.source_count == 0


def test_orderer_round_robins_sources_while_preserving_retrieval_order_per_source():
    evidence = EvidenceCollection((
        make_evidence("E1", 1, "a#0", "doc-a", "A first", source="a.md"),
        make_evidence("E2", 2, "a#1", "doc-a", "A second", source="a.md"),
        make_evidence("E3", 3, "a#2", "doc-a", "A third", source="a.md"),
        make_evidence("E4", 4, "b#0", "doc-b", "B first", source="b.md"),
        make_evidence("E5", 5, "c#0", "doc-c", "C first", source="c.md"),
    ))

    result = EvidenceOrderer().order(evidence)

    assert ids(result.evidence) == ("E1", "E4", "E5", "E2", "E3")
    assert [item.rank for item in result.evidence.items] == [1, 4, 5, 2, 3]
    assert result.report.source_count == 3


def test_orderer_sorts_input_by_original_rank_before_source_balancing():
    evidence = EvidenceCollection((
        make_evidence("E3", 3, "b#0", "doc-b", "B first", source="b.md"),
        make_evidence("E1", 1, "a#0", "doc-a", "A first", source="a.md"),
        make_evidence("E2", 2, "a#1", "doc-a", "A second", source="a.md"),
    ))

    result = EvidenceOrderer().order(evidence)

    assert result.report.input_evidence_ids == ("E1", "E2", "E3")
    assert ids(result.evidence) == ("E1", "E3", "E2")


def test_orderer_deduplicates_identical_content_from_same_source():
    first = make_evidence("E1", 1, "a#0", "doc-a", "same passage", source="a.md")
    duplicate = make_evidence(
        "E2", 2, "a#9", "doc-a", "same passage", source="a.md"
    )
    evidence = EvidenceCollection((first, duplicate))

    result = EvidenceOrderer().order(evidence)

    assert ids(result.evidence) == ("E1",)
    assert result.report.deduplicated_evidence_ids == ("E2",)
    assert result.evidence.items[0] is first


def test_orderer_keeps_highest_ranked_duplicate_even_when_input_is_unsorted():
    later = make_evidence("E2", 2, "a#2", "doc-a", "same passage", source="a.md")
    earlier = make_evidence("E1", 1, "a#1", "doc-a", "same passage", source="a.md")

    result = EvidenceOrderer().order(EvidenceCollection((later, earlier)))

    assert ids(result.evidence) == ("E1",)
    assert result.report.deduplicated_evidence_ids == ("E2",)


def test_orderer_preserves_identical_text_from_different_sources_for_corroboration():
    first = make_evidence("E1", 1, "a#0", "doc-a", "same fact", source="a.md")
    second = make_evidence("E2", 2, "b#0", "doc-b", "same fact", source="b.md")

    result = EvidenceOrderer().order(EvidenceCollection((first, second)))

    assert ids(result.evidence) == ("E1", "E2")
    assert result.report.deduplicated_evidence_ids == ()
    assert result.report.source_count == 2


def test_orderer_keeps_distinct_passages_from_the_same_source():
    first = make_evidence("E1", 1, "a#0", "doc-a", "first passage", source="a.md")
    second = make_evidence("E2", 2, "a#1", "doc-a", "second passage", source="a.md")

    result = EvidenceOrderer().order(EvidenceCollection((first, second)))

    assert ids(result.evidence) == ("E1", "E2")
    assert result.report.deduplicated_evidence_ids == ()


def test_orderer_groups_documents_with_the_same_source_locator():
    first = make_evidence("E1", 1, "a#0", "doc-a", "passage one", source="shared.pdf")
    second = make_evidence("E2", 2, "b#0", "doc-b", "passage two", source="shared.pdf")
    third = make_evidence("E3", 3, "c#0", "doc-c", "other source", source="other.pdf")

    result = EvidenceOrderer().order(EvidenceCollection((first, second, third)))

    assert ids(result.evidence) == ("E1", "E3", "E2")
    assert result.report.source_count == 2


def test_orderer_deduplicates_same_content_from_documents_with_same_source_locator():
    first = make_evidence("E1", 1, "a#0", "doc-a", "same passage", source="shared.pdf")
    duplicate = make_evidence(
        "E2", 2, "b#0", "doc-b", "same passage", source="shared.pdf"
    )

    result = EvidenceOrderer().order(EvidenceCollection((first, duplicate)))

    assert ids(result.evidence) == ("E1",)
    assert result.report.deduplicated_evidence_ids == ("E2",)


def test_orderer_uses_doc_id_as_source_identity_when_source_is_missing():
    first = make_evidence("E1", 1, "a#0", "doc-a", "same passage")
    duplicate = make_evidence("E2", 2, "a#1", "doc-a", "same passage")
    independent = make_evidence("E3", 3, "b#0", "doc-b", "same passage")

    result = EvidenceOrderer().order(
        EvidenceCollection((first, duplicate, independent))
    )

    assert ids(result.evidence) == ("E1", "E3")
    assert result.report.deduplicated_evidence_ids == ("E2",)
    assert result.report.source_count == 2


def test_orderer_deduplicates_by_exact_content_not_casefold_or_whitespace():
    first = make_evidence("E1", 1, "a#0", "doc-a", "Policy A", source="a.md")
    different_case = make_evidence(
        "E2", 2, "a#1", "doc-a", "policy a", source="a.md"
    )
    different_whitespace = make_evidence(
        "E3", 3, "a#2", "doc-a", "Policy  A", source="a.md"
    )

    result = EvidenceOrderer().order(
        EvidenceCollection((first, different_case, different_whitespace))
    )

    assert ids(result.evidence) == ("E1", "E2", "E3")
    assert result.report.deduplicated_evidence_ids == ()


def test_orderer_preserves_evidence_objects_and_provenance():
    first = make_evidence(
        "E1", 1, "a#0", "doc-a", "first", source="a.md",
        title="A", metadata={"section": "one"},
    )
    second = make_evidence(
        "E2", 2, "b#0", "doc-b", "second", source="b.md",
        title="B", metadata={"section": "two"},
    )

    result = EvidenceOrderer().order(EvidenceCollection((first, second)))

    by_id = {item.evidence_id: item for item in result.evidence.items}
    assert by_id["E1"] is first
    assert by_id["E2"] is second
    assert by_id["E1"].source == "a.md"
    assert by_id["E1"].title == "A"
    assert by_id["E1"].metadata == {"section": "one"}
    assert by_id["E1"].content_sha256 == first.content_sha256
    assert by_id["E1"].chunk_revision_sha256 == first.chunk_revision_sha256


def test_orderer_does_not_mutate_input_collection_or_evidence_ranks():
    first = make_evidence("E1", 1, "a#0", "doc-a", "A1", source="a.md")
    second = make_evidence("E2", 2, "a#1", "doc-a", "A2", source="a.md")
    third = make_evidence("E3", 3, "b#0", "doc-b", "B1", source="b.md")
    original = EvidenceCollection((first, second, third))

    result = EvidenceOrderer().order(original)

    assert ids(original) == ("E1", "E2", "E3")
    assert [item.rank for item in original.items] == [1, 2, 3]
    assert [item.rank for item in result.evidence.items] == [1, 3, 2]


def test_orderer_is_deterministic_for_the_same_input():
    items = (
        make_evidence("E1", 1, "a#0", "doc-a", "A1", source="a.md"),
        make_evidence("E2", 2, "b#0", "doc-b", "B1", source="b.md"),
        make_evidence("E3", 3, "a#1", "doc-a", "A2", source="a.md"),
        make_evidence("E4", 4, "c#0", "doc-c", "C1", source="c.md"),
    )
    collection = EvidenceCollection(items)
    orderer = EvidenceOrderer()

    first = orderer.order(collection)
    second = orderer.order(collection)

    assert ids(first.evidence) == ids(second.evidence)
    assert first.report == second.report


def test_orderer_rejects_non_evidence_collection():
    with pytest.raises(TypeError, match="evidence must be an EvidenceCollection"):
        EvidenceOrderer().order(["E1"])


def test_orderer_report_records_rank_ordered_input_and_final_order():
    items = (
        make_evidence("E1", 1, "a#0", "doc-a", "same", source="a.md"),
        make_evidence("E2", 2, "a#1", "doc-a", "same", source="a.md"),
        make_evidence("E3", 3, "b#0", "doc-b", "other", source="b.md"),
    )

    result = EvidenceOrderer().order(EvidenceCollection(items))

    assert result.report.input_evidence_ids == ("E1", "E2", "E3")
    assert result.report.retained_evidence_ids == ("E1", "E3")
    assert result.report.deduplicated_evidence_ids == ("E2",)
    assert result.report.source_count == 2
