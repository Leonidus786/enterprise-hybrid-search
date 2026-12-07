"""Tests for Phase 4.6 evidence-aware context building."""

import pytest

from hs.chunking import Chunk
from hs.context_builder import EvidenceContextBuilder
from hs.evidence import EvidenceCollection


class StubPipeline:
    def __init__(self, chunks, result_ids):
        self.chunks = list(chunks)
        self.result_ids = result_ids
        self.calls = []

    def search(self, query, mode="hybrid", k=10):
        self.calls.append((query, mode, k))
        return self.result_ids


def make_chunk(chunk_id="doc-1#0", doc_id="doc-1", text="retrieved evidence"):
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        source="docs/source.md",
        title="Source document",
        metadata={"section": "retrieval"},
        document_revision_sha256="a" * 64,
        chunking_config={"algorithm": "whole_document", "version": 1},
    )


def test_builder_maps_ranked_ids_to_original_chunks_in_returned_order():
    first = make_chunk("doc-1#0", "doc-1", "first evidence")
    second = make_chunk("doc-2#0", "doc-2", "second evidence")
    pipeline = StubPipeline([first, second], ["doc-2#0", "doc-1#0"])

    collection = EvidenceContextBuilder(pipeline).build(
        "retrieval question", mode="hybrid_rerank", k=2
    )

    assert isinstance(collection, EvidenceCollection)
    assert [(item.evidence_id, item.rank) for item in collection.items] == [
        ("E1", 1),
        ("E2", 2),
    ]
    assert [item.chunk_id for item in collection.items] == ["doc-2#0", "doc-1#0"]
    assert [item.text for item in collection.items] == [
        "second evidence",
        "first evidence",
    ]
    assert collection.items[0].chunk is second
    assert collection.items[1].chunk is first


def test_builder_calls_pipeline_search_once_with_requested_arguments():
    chunk = make_chunk()
    pipeline = StubPipeline([chunk], [chunk.chunk_id])

    EvidenceContextBuilder(pipeline).build("query text", mode="dense", k=7)

    assert pipeline.calls == [("query text", "dense", 7)]


def test_builder_returns_valid_empty_collection_when_search_has_no_hits():
    pipeline = StubPipeline([make_chunk()], [])

    collection = EvidenceContextBuilder(pipeline).build("query with no hits")

    assert isinstance(collection, EvidenceCollection)
    assert collection.items == ()


def test_builder_preserves_distinct_chunks_from_the_same_document():
    first = make_chunk("doc-1#0", "doc-1", "first passage")
    second = make_chunk("doc-1#1", "doc-1", "second passage")
    pipeline = StubPipeline([first, second], [first.chunk_id, second.chunk_id])

    collection = EvidenceContextBuilder(pipeline).build("query", k=2)

    assert [item.chunk_id for item in collection.items] == ["doc-1#0", "doc-1#1"]
    assert [item.doc_id for item in collection.items] == ["doc-1", "doc-1"]
    assert [item.rank for item in collection.items] == [1, 2]


def test_builder_preserves_chunk_provenance_and_does_not_fabricate_revision():
    chunk = make_chunk()
    chunk_without_revision = Chunk(
        chunk_id="legacy#0",
        doc_id="legacy",
        text="legacy retrieved passage",
        source=None,
        title=None,
        document_revision_sha256=None,
    )
    pipeline = StubPipeline(
        [chunk, chunk_without_revision], [chunk.chunk_id, "legacy#0"]
    )

    collection = EvidenceContextBuilder(pipeline).build("query", k=2)

    first, second = collection.items
    assert first.source == chunk.source
    assert first.title == chunk.title
    assert first.metadata == chunk.metadata
    assert first.document_revision_sha256 == chunk.document_revision_sha256
    assert first.content_sha256 == chunk.content_sha256
    assert first.chunk_revision_sha256 == chunk.revision_sha256
    assert second.source is None
    assert second.title is None
    assert second.document_revision_sha256 is None


@pytest.mark.parametrize("result_ids", [["not-in-corpus#0"], ["doc-1#0", "unknown"]])
def test_builder_rejects_chunk_ids_not_in_pipeline_corpus(result_ids):
    pipeline = StubPipeline([make_chunk()], result_ids)

    with pytest.raises(ValueError, match="unknown retrieved chunk_id"):
        EvidenceContextBuilder(pipeline).build("query", k=3)


def test_builder_rejects_blank_retrieved_chunk_id():
    pipeline = StubPipeline([make_chunk()], [""])

    with pytest.raises(ValueError, match="retrieved chunk IDs must be non-empty strings"):
        EvidenceContextBuilder(pipeline).build("query")


def test_builder_rejects_duplicate_retrieval_ids_instead_of_silently_deduplicating():
    chunk = make_chunk()
    pipeline = StubPipeline([chunk], [chunk.chunk_id, chunk.chunk_id])

    with pytest.raises(ValueError, match="duplicate retrieved chunk_id"):
        EvidenceContextBuilder(pipeline).build("query", k=2)


@pytest.mark.parametrize("result_ids", [None, "doc-1#0", b"doc-1#0", 3])
def test_builder_rejects_non_sequence_search_results(result_ids):
    pipeline = StubPipeline([make_chunk()], result_ids)

    with pytest.raises(TypeError, match="search must return a sequence"):
        EvidenceContextBuilder(pipeline).build("query")


@pytest.mark.parametrize("result_ids", [[1], [None], [object()]])
def test_builder_rejects_non_string_retrieved_ids(result_ids):
    pipeline = StubPipeline([make_chunk()], result_ids)

    with pytest.raises(TypeError, match="retrieved chunk IDs must be strings"):
        EvidenceContextBuilder(pipeline).build("query")


def test_builder_rejects_search_result_count_above_requested_k():
    first = make_chunk("doc-1#0", "doc-1")
    second = make_chunk("doc-2#0", "doc-2")
    pipeline = StubPipeline([first, second], [first.chunk_id, second.chunk_id])

    with pytest.raises(ValueError, match="more results than requested k"):
        EvidenceContextBuilder(pipeline).build("query", k=1)


def test_builder_rejects_duplicate_chunk_ids_in_pipeline_corpus():
    first = make_chunk("doc-1#0", "doc-1", "first")
    duplicate = make_chunk("doc-1#0", "doc-2", "second")
    pipeline = StubPipeline([first, duplicate], [first.chunk_id])

    with pytest.raises(ValueError, match="duplicate chunk_id in pipeline corpus"):
        EvidenceContextBuilder(pipeline)


def test_builder_rejects_non_chunk_entries_in_pipeline_corpus():
    pipeline = StubPipeline([make_chunk(), object()], [])

    with pytest.raises(TypeError, match="pipeline chunks must contain only Chunk"):
        EvidenceContextBuilder(pipeline)


def test_builder_rejects_pipeline_without_search_method():
    pipeline = type("PipelineWithoutSearch", (), {"chunks": [make_chunk()]})()

    with pytest.raises(TypeError, match="pipeline must provide callable search"):
        EvidenceContextBuilder(pipeline)


def test_builder_rejects_pipeline_without_chunks():
    pipeline = type("PipelineWithoutChunks", (), {"search": lambda *args, **kwargs: []})()

    with pytest.raises(TypeError, match="pipeline must expose chunks"):
        EvidenceContextBuilder(pipeline)


@pytest.mark.parametrize("query", [None, 1, [], {}])
def test_builder_rejects_non_string_query(query):
    pipeline = StubPipeline([make_chunk()], [])

    with pytest.raises(TypeError, match="query must be a string"):
        EvidenceContextBuilder(pipeline).build(query)


@pytest.mark.parametrize("query", ["", " ", "\t\n"])
def test_builder_rejects_blank_query(query):
    pipeline = StubPipeline([make_chunk()], [])

    with pytest.raises(ValueError, match="query must be non-empty"):
        EvidenceContextBuilder(pipeline).build(query)


@pytest.mark.parametrize("mode", [None, 1, [], ""])
def test_builder_rejects_invalid_mode_type_or_blank_value(mode):
    pipeline = StubPipeline([make_chunk()], [])

    with pytest.raises((TypeError, ValueError)):
        EvidenceContextBuilder(pipeline).build("query", mode=mode)


@pytest.mark.parametrize("k", [0, -1, True, False, 1.5, "2", None])
def test_builder_rejects_invalid_k(k):
    pipeline = StubPipeline([make_chunk()], [])

    with pytest.raises((TypeError, ValueError)):
        EvidenceContextBuilder(pipeline).build("query", k=k)


def test_builder_detects_pipeline_corpus_replacement_after_construction():
    chunk = make_chunk()
    pipeline = StubPipeline([chunk], [chunk.chunk_id])
    builder = EvidenceContextBuilder(pipeline)
    pipeline.chunks = [make_chunk("other#0", "other")]

    with pytest.raises(ValueError, match="pipeline corpus changed after builder creation"):
        builder.build("query")


def test_builder_does_not_swallow_retrieval_errors():
    class FailingPipeline(StubPipeline):
        def search(self, query, mode="hybrid", k=10):
            raise RuntimeError("retrieval backend failed")

    pipeline = FailingPipeline([make_chunk()], [])

    with pytest.raises(RuntimeError, match="retrieval backend failed"):
        EvidenceContextBuilder(pipeline).build("query")
