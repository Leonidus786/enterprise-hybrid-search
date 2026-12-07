"""Contract tests for Phase 4.5 evidence and citation data models."""

from dataclasses import FrozenInstanceError

import pytest

from hs.chunking import Chunk
from hs.evidence import Citation, Evidence, EvidenceCollection


DOC_REVISION = "a" * 64


def make_chunk(
    *,
    chunk_id="doc-1#0",
    doc_id="doc-1",
    text="The evidence supports hybrid retrieval.",
    document_revision_sha256=DOC_REVISION,
):
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        source="docs/retrieval.md",
        title="Retrieval design",
        metadata={"section": "ranking", "labels": ["retrieval", "search"]},
        document_revision_sha256=document_revision_sha256,
        chunking_config={"algorithm": "whole_document", "version": 1},
    )


def make_evidence(
    evidence_id="E1",
    rank=1,
    *,
    chunk=None,
):
    return Evidence(
        evidence_id=evidence_id,
        rank=rank,
        chunk=make_chunk() if chunk is None else chunk,
    )


def test_evidence_retains_exact_chunk_identity_and_provenance():
    chunk = make_chunk()

    evidence = Evidence(evidence_id="E1", rank=1, chunk=chunk)

    assert evidence.evidence_id == "E1"
    assert evidence.rank == 1
    assert evidence.chunk is chunk
    assert evidence.doc_id == chunk.doc_id
    assert evidence.chunk_id == chunk.chunk_id
    assert evidence.text == chunk.text
    assert evidence.source == chunk.source
    assert evidence.title == chunk.title
    assert evidence.metadata == chunk.metadata
    assert evidence.document_revision_sha256 == chunk.document_revision_sha256
    assert evidence.content_sha256 == chunk.content_sha256
    assert evidence.chunk_revision_sha256 == chunk.revision_sha256


def test_evidence_allows_unknown_parent_revision_without_fabricating_one():
    chunk = make_chunk(document_revision_sha256=None)

    evidence = Evidence(evidence_id="E1", rank=1, chunk=chunk)

    assert evidence.document_revision_sha256 is None
    assert evidence.chunk_revision_sha256 == chunk.revision_sha256


@pytest.mark.parametrize("evidence_id", ["", " ", None, 1])
def test_evidence_rejects_invalid_evidence_id(evidence_id):
    with pytest.raises((TypeError, ValueError)):
        Evidence(evidence_id=evidence_id, rank=1, chunk=make_chunk())


@pytest.mark.parametrize("rank", [0, -1, True, False, 1.5, "1", None])
def test_evidence_rejects_invalid_rank(rank):
    with pytest.raises((TypeError, ValueError)):
        Evidence(evidence_id="E1", rank=rank, chunk=make_chunk())


def test_evidence_rejects_non_chunk_source():
    with pytest.raises(TypeError):
        Evidence(evidence_id="E1", rank=1, chunk=object())


@pytest.mark.parametrize(
    "chunk",
    [
        make_chunk(chunk_id=""),
        make_chunk(doc_id=""),
        make_chunk(text="   "),
    ],
)
def test_evidence_rejects_chunks_without_citable_identity_or_content(chunk):
    with pytest.raises(ValueError):
        Evidence(evidence_id="E1", rank=1, chunk=chunk)


def test_evidence_is_frozen():
    evidence = make_evidence()

    with pytest.raises(FrozenInstanceError):
        evidence.rank = 2


def test_citation_references_an_evidence_id_and_optional_quote():
    citation = Citation(evidence_id="E1", quote="hybrid retrieval")

    assert citation.evidence_id == "E1"
    assert citation.quote == "hybrid retrieval"
    assert Citation(evidence_id="E2").quote is None


@pytest.mark.parametrize("evidence_id", ["", " ", None, 1])
def test_citation_rejects_invalid_evidence_id(evidence_id):
    with pytest.raises((TypeError, ValueError)):
        Citation(evidence_id=evidence_id)


@pytest.mark.parametrize("quote", ["", " ", 1, None])
def test_citation_rejects_invalid_quote_value_when_supplied(quote):
    if quote is None:
        assert Citation(evidence_id="E1", quote=None).quote is None
    else:
        with pytest.raises((TypeError, ValueError)):
            Citation(evidence_id="E1", quote=quote)


def test_citation_is_frozen():
    citation = Citation(evidence_id="E1")

    with pytest.raises(FrozenInstanceError):
        citation.evidence_id = "E2"


def test_evidence_collection_preserves_order_and_is_tuple_backed():
    first = make_evidence("E1", 1)
    second = make_evidence(
        "E2", 2, chunk=make_chunk(chunk_id="doc-2#0", doc_id="doc-2")
    )

    collection = EvidenceCollection(items=[first, second])

    assert collection.items == (first, second)
    assert isinstance(collection.items, tuple)


def test_evidence_collection_allows_empty_collection_for_no_evidence_case():
    assert EvidenceCollection(items=()).items == ()


def test_evidence_collection_rejects_duplicate_evidence_ids():
    first = make_evidence("E1", 1)
    second = make_evidence(
        "E1", 2, chunk=make_chunk(chunk_id="doc-2#0", doc_id="doc-2")
    )

    with pytest.raises(ValueError, match="duplicate evidence_id"):
        EvidenceCollection(items=(first, second))


def test_evidence_collection_rejects_duplicate_chunk_ids():
    first = make_evidence("E1", 1)
    second = make_evidence("E2", 2)

    with pytest.raises(ValueError, match="duplicate chunk_id"):
        EvidenceCollection(items=(first, second))


def test_evidence_collection_rejects_duplicate_ranks():
    first = make_evidence("E1", 1)
    second = make_evidence(
        "E2", 1, chunk=make_chunk(chunk_id="doc-2#0", doc_id="doc-2")
    )

    with pytest.raises(ValueError, match="duplicate rank"):
        EvidenceCollection(items=(first, second))


def test_evidence_collection_rejects_non_evidence_items():
    with pytest.raises(TypeError):
        EvidenceCollection(items=(make_evidence(), object()))

def test_evidence_metadata_and_hashes_are_snapshotted():
    chunk = make_chunk()
    evidence = Evidence(evidence_id="E1", rank=1, chunk=chunk)
    original_metadata = evidence.metadata
    original_chunk_hash = evidence.chunk_revision_sha256
    original_content_hash = evidence.content_sha256

    chunk.metadata["section"] = "mutated"
    chunk.metadata["labels"].append("mutated")
    exposed_metadata = evidence.metadata
    exposed_metadata["labels"].append("caller mutation")

    assert evidence.metadata == original_metadata
    assert evidence.chunk_revision_sha256 == original_chunk_hash
    assert evidence.content_sha256 == original_content_hash


def test_evidence_text_and_identity_are_snapshotted():
    chunk = make_chunk()
    evidence = Evidence(evidence_id="E1", rank=1, chunk=chunk)

    # Bypass the frozen dataclass deliberately to model a shared mutable object
    # being changed by code outside the evidence layer.
    object.__setattr__(chunk, "text", "mutated after evidence creation")
    object.__setattr__(chunk, "chunk_id", "mutated#0")
    object.__setattr__(chunk, "doc_id", "mutated")

    assert evidence.text == "The evidence supports hybrid retrieval."
    assert evidence.chunk_id == "doc-1#0"
    assert evidence.doc_id == "doc-1"
    assert evidence.content_sha256 != chunk.content_sha256
