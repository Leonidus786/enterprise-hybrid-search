"""Typed evidence and citation value objects for grounded RAG.

These models preserve the identity and provenance of existing ``Chunk``
instances. They do not establish that a chunk was retrieved for a particular
query; the retrieval/context-building boundary must enforce that separately.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .chunking import Chunk


def _require_nonempty_string(value: object, field_name: str) -> str:
    """Validate a string identifier or quote without silently normalizing it."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Evidence:
    """A query-scoped reference to one retrieved source chunk.

    ``evidence_id`` is the short citation handle (for example, ``E1``), while
    ``chunk`` retains the exact existing source object and its stable IDs/hashes.
    ``rank`` is the one-based position in the retrieval ordering. Scores are
    intentionally omitted because ``HybridPipeline.search`` currently returns
    IDs only and does not expose a final score. Provenance properties are
    snapshotted at construction so later mutation of the legacy chunk metadata
    dictionary cannot silently change the evidence record.
    """

    evidence_id: str
    rank: int
    chunk: Chunk
    _doc_id: str = field(init=False, repr=False, compare=False, hash=False)
    _chunk_id: str = field(init=False, repr=False, compare=False, hash=False)
    _text: str = field(init=False, repr=False, compare=False, hash=False)
    _source: str | None = field(init=False, repr=False, compare=False, hash=False)
    _title: str | None = field(init=False, repr=False, compare=False, hash=False)
    _metadata: dict[str, Any] = field(init=False, repr=False, compare=False, hash=False)
    _document_revision_sha256: str | None = field(
        init=False, repr=False, compare=False, hash=False
    )
    _content_sha256: str = field(init=False, repr=False, compare=False, hash=False)
    _chunk_revision_sha256: str = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        _require_nonempty_string(self.evidence_id, "evidence_id")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an integer")
        if self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not isinstance(self.chunk, Chunk):
            raise TypeError("chunk must be a Chunk")

        # Chunk is intentionally reused, not copied. Validate the fields needed
        # to cite it even though legacy Chunk construction permits empty values.
        _require_nonempty_string(self.chunk.chunk_id, "chunk.chunk_id")
        _require_nonempty_string(self.chunk.doc_id, "chunk.doc_id")
        _require_nonempty_string(self.chunk.text, "chunk.text")

        # Chunk is frozen only at the dataclass attribute level; its nested
        # metadata dictionary remains mutable. Capture all evidence-facing
        # fields now, and return a defensive metadata copy from the property.
        object.__setattr__(self, "_doc_id", self.chunk.doc_id)
        object.__setattr__(self, "_chunk_id", self.chunk.chunk_id)
        object.__setattr__(self, "_text", self.chunk.text)
        object.__setattr__(self, "_source", self.chunk.source)
        object.__setattr__(self, "_title", self.chunk.title)
        object.__setattr__(self, "_metadata", deepcopy(self.chunk.metadata))
        object.__setattr__(
            self, "_document_revision_sha256", self.chunk.document_revision_sha256
        )
        object.__setattr__(self, "_content_sha256", self.chunk.content_sha256)
        object.__setattr__(self, "_chunk_revision_sha256", self.chunk.revision_sha256)

    @property
    def doc_id(self) -> str:
        return self._doc_id

    @property
    def chunk_id(self) -> str:
        return self._chunk_id

    @property
    def text(self) -> str:
        return self._text

    @property
    def source(self) -> str | None:
        return self._source

    @property
    def title(self) -> str | None:
        return self._title

    @property
    def metadata(self) -> dict[str, Any]:
        return deepcopy(self._metadata)

    @property
    def document_revision_sha256(self) -> str | None:
        return self._document_revision_sha256

    @property
    def content_sha256(self) -> str:
        return self._content_sha256

    @property
    def chunk_revision_sha256(self) -> str:
        return self._chunk_revision_sha256


@dataclass(frozen=True)
class Citation:
    """A citation marker that refers to an evidence ID.

    Membership in the current evidence set and quote support are validated by
    the answer-validation layer, not by this lightweight value object.
    """

    evidence_id: str
    quote: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_string(self.evidence_id, "evidence_id")
        if self.quote is not None:
            _require_nonempty_string(self.quote, "quote")


@dataclass(frozen=True)
class EvidenceCollection:
    """An ordered, immutable container of unique evidence references."""

    items: tuple[Evidence, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, Iterable):
            raise TypeError("items must be an iterable of Evidence instances")
        try:
            items = tuple(self.items)
        except TypeError as exc:
            raise TypeError("items must be an iterable of Evidence instances") from exc

        evidence_ids: set[str] = set()
        chunk_ids: set[str] = set()
        ranks: set[int] = set()

        for item in items:
            if not isinstance(item, Evidence):
                raise TypeError("items must contain only Evidence instances")
            if item.evidence_id in evidence_ids:
                raise ValueError(f"duplicate evidence_id: {item.evidence_id!r}")
            if item.chunk_id in chunk_ids:
                raise ValueError(f"duplicate chunk_id: {item.chunk_id!r}")
            if item.rank in ranks:
                raise ValueError(f"duplicate rank: {item.rank!r}")
            evidence_ids.add(item.evidence_id)
            chunk_ids.add(item.chunk_id)
            ranks.add(item.rank)

        object.__setattr__(self, "items", items)
