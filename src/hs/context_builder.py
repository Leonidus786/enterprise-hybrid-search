"""Build query-scoped evidence from results returned by a retrieval pipeline.

The builder deliberately does not estimate token usage, deduplicate sources, or
rewrite retrieved text. Those policies belong to later context-management steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from .chunking import Chunk
from .evidence import Evidence, EvidenceCollection


class EvidenceContextBuilder:
    """Resolve ranked retrieval IDs into immutable, provenance-aware evidence.

    The builder snapshots the pipeline corpus at construction. If that corpus
    is replaced, reordered, or mutated later, building fails closed rather than
    resolving a result against a different corpus than the one originally
    inspected.
    """

    def __init__(self, pipeline: Any) -> None:
        search = getattr(pipeline, "search", None)
        if not callable(search):
            raise TypeError("pipeline must provide callable search")

        if not hasattr(pipeline, "chunks"):
            raise TypeError("pipeline must expose chunks")

        chunks = pipeline.chunks
        if isinstance(chunks, (str, bytes, bytearray)) or not isinstance(
            chunks, Sequence
        ):
            raise TypeError("pipeline chunks must be a sequence")

        by_chunk_id: dict[str, Chunk] = {}
        for chunk in chunks:
            if not isinstance(chunk, Chunk):
                raise TypeError("pipeline chunks must contain only Chunk instances")
            chunk_id = chunk.chunk_id
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("pipeline chunk IDs must be non-empty strings")
            if chunk_id in by_chunk_id:
                raise ValueError(f"duplicate chunk_id in pipeline corpus: {chunk_id!r}")
            by_chunk_id[chunk_id] = chunk

        self._pipeline = pipeline
        self._by_chunk_id = by_chunk_id
        self._corpus_signature = self._signature(tuple(chunks))

    @staticmethod
    def _signature(chunks: tuple[Chunk, ...]) -> tuple[tuple[Any, ...], ...]:
        """Capture identity and citation-relevant fields, including nested metadata."""
        return tuple(
            (
                id(chunk),
                chunk.chunk_id,
                chunk.doc_id,
                chunk.text,
                chunk.source,
                chunk.title,
                deepcopy(chunk.metadata),
                chunk.document_revision_sha256,
                chunk.content_sha256,
                chunk.revision_sha256,
            )
            for chunk in chunks
        )

    def _ensure_corpus_unchanged(self) -> None:
        current_chunks = self._pipeline.chunks
        if isinstance(current_chunks, (str, bytes, bytearray)) or not isinstance(
            current_chunks, Sequence
        ):
            raise ValueError("pipeline corpus changed after builder creation")
        try:
            current_signature = self._signature(tuple(current_chunks))
        except Exception as exc:
            raise ValueError(
                "pipeline corpus changed after builder creation"
            ) from exc
        if current_signature != self._corpus_signature:
            raise ValueError("pipeline corpus changed after builder creation")

    def build(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        k: int = 10,
    ) -> EvidenceCollection:
        """Retrieve chunks and wrap their exact objects in ranked Evidence items."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must be non-empty")
        if not isinstance(mode, str):
            raise TypeError("mode must be a string")
        if not mode.strip():
            raise ValueError("mode must be non-empty")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be a positive integer")

        self._ensure_corpus_unchanged()
        result_ids = self._pipeline.search(query, mode=mode, k=k)

        if isinstance(result_ids, (str, bytes, bytearray)) or not isinstance(
            result_ids, Sequence
        ):
            raise TypeError("search must return a sequence of chunk IDs")
        if len(result_ids) > k:
            raise ValueError("search returned more results than requested k")

        seen_ids: set[str] = set()
        evidence_items: list[Evidence] = []
        for rank, chunk_id in enumerate(result_ids, start=1):
            if not isinstance(chunk_id, str):
                raise TypeError("retrieved chunk IDs must be strings")
            if not chunk_id.strip():
                raise ValueError("retrieved chunk IDs must be non-empty strings")
            if chunk_id in seen_ids:
                raise ValueError(f"duplicate retrieved chunk_id: {chunk_id!r}")
            seen_ids.add(chunk_id)

            chunk = self._by_chunk_id.get(chunk_id)
            if chunk is None:
                raise ValueError(f"unknown retrieved chunk_id: {chunk_id!r}")

            evidence_items.append(
                Evidence(
                    evidence_id=f"E{rank}",
                    rank=rank,
                    chunk=chunk,
                )
            )

        return EvidenceCollection(tuple(evidence_items))
