"""Phase 5B retrieval adapter. No model loading at module import."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .context_builder import EvidenceContextBuilder
from .evidence import EvidenceCollection
from .index_store import load_current_index_snapshot
from .models import sentence_embedder
from .pipeline import HybridPipeline

Mode = Literal['bm25', 'dense', 'hybrid']


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class QueryRequest(Contract):
    query: str = Field(min_length=1, max_length=4096)
    k: int = Field(default=10, ge=1, le=50)

    @field_validator('query')
    @classmethod
    def valid_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('query must not be blank')
        value.encode('utf-8')
        return value


class SearchRequest(QueryRequest):
    mode: Mode = 'hybrid'


class CompareRequest(QueryRequest):
    modes: list[Mode] = Field(min_length=2, max_length=3)

    @field_validator('modes')
    @classmethod
    def unique_modes(cls, value: list[Mode]) -> list[Mode]:
        if len(set(value)) != len(value):
            raise ValueError('modes must be unique')
        return value


class SearchHit(Contract):
    rank: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    title: str | None
    source: str | None
    text: str
    content_sha256: str
    chunk_revision_sha256: str
    document_revision_sha256: str | None


class SearchResult(Contract):
    mode: Mode
    index_id: str
    corpus_fingerprint_sha256: str
    k: int
    hits: list[SearchHit]
    retrieval_ms: float = Field(ge=0)
    rerank_ms: float = Field(ge=0)
    service_ms: float = Field(ge=0)


class CompareResult(Contract):
    results: list[SearchResult]


class RetrievalService:
    """Owns one snapshot-bound pipeline. Serialize mutable timing state.

    This is per-process serialization, not bounded request admission.
    Do not share the pipeline with callers outside this service.
    """
    def __init__(self, pipeline: HybridPipeline, *, index_id: str,
                 corpus_fingerprint_sha256: str):
        if not pipeline.chunks:
            raise ValueError('empty index is not ready')
        self._pipeline = pipeline
        self._builder = EvidenceContextBuilder(pipeline)
        self._lock = Lock()
        self.index_id = index_id
        self.corpus_fingerprint_sha256 = corpus_fingerprint_sha256

    def _search(self, query: str, mode: Mode, k: int) -> SearchResult:
        started = perf_counter()
        evidence = self._builder.build(query, mode=mode, k=k)
        timing = dict(self._pipeline.last_timing_ms)
        hits = [SearchHit(rank=e.rank, chunk_id=e.chunk_id, doc_id=e.doc_id,
                          title=e.title, source=e.source, text=e.text,
                          content_sha256=e.content_sha256,
                          chunk_revision_sha256=e.chunk_revision_sha256,
                          document_revision_sha256=e.document_revision_sha256)
                for e in evidence.items]
        return SearchResult(mode=mode, index_id=self.index_id,
                            corpus_fingerprint_sha256=self.corpus_fingerprint_sha256,
                            k=k, hits=hits, retrieval_ms=timing['retrieval'],
                            rerank_ms=timing['rerank'],
                            service_ms=(perf_counter()-started)*1000)

    def build(self, query: str, *, mode: str = 'hybrid', k: int = 10) -> EvidenceCollection:
        """RAG context-builder adapter: share the retrieval lock, not LLM time."""
        with self._lock:
            return self._builder.build(query, mode=mode, k=k)

    def search(self, request: SearchRequest) -> SearchResult:
        with self._lock:
            return self._search(request.query, request.mode, request.k)

    def compare(self, request: CompareRequest) -> CompareResult:
        with self._lock:
            return CompareResult(results=[self._search(request.query, mode, request.k)
                                          for mode in request.modes])


def service_from_snapshot(snapshot, query_embed_fn) -> RetrievalService:
    """Reuse stored vectors and the core's revision/config identity checks."""
    manifest = snapshot.manifest
    pipeline = HybridPipeline.from_snapshot(
        snapshot, query_embed_fn=query_embed_fn,
        query_prefix=manifest['embedding']['config'].get('query_prefix', ''))
    service = RetrievalService(pipeline, index_id=manifest['index_id'],
                               corpus_fingerprint_sha256=manifest['corpus']['fingerprint_sha256'])
    # Probe the actual query path before readiness. No document re-embedding.
    if not service.search(SearchRequest(query='index readiness probe', mode='dense', k=1)).hits:
        raise ValueError('dense readiness probe returned no results')
    return service


def load_configured_service() -> RetrievalService | None:
    root = os.environ.get('EHS_INDEX_ROOT')
    if not root:
        return None
    # Explicit offline policy: no implicit model download from this API batch.
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise ValueError('offline environment required')
    path = Path(root)
    if not path.is_absolute():
        raise ValueError('index root must be absolute')
    snapshot = load_current_index_snapshot(path)
    identity = snapshot.manifest['embedding']
    embedder = sentence_embedder(identity['model_id'], revision=identity['model_revision'])
    return service_from_snapshot(snapshot, embedder)
