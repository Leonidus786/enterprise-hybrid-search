"""Phase 5D: opt-in grounded answer HTTP boundary, no model calls on import."""
from __future__ import annotations

import os
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field

from .api_retrieval import Contract, RetrievalService, SearchHit, SearchRequest
from .citation_validation import GroundedAnswer
from .llm import LLMProvider
from .prompting import GroundedAnswerPromptBuilder
from .rag import Abstention, AbstentionReason, GroundedRAGEngine
from .token_budget import TokenBudget, TokenBudgetManager, TokenCounter


class AnswerRequest(SearchRequest):
    """Reuse the existing validated query, mode and k contract."""


class AnswerCitation(SearchHit):
    evidence_id: str
    quote: str | None


class AnswerMetadata(Contract):
    index_id: str
    corpus_fingerprint_sha256: str
    mode: Literal['bm25', 'dense', 'hybrid']
    k: int
    provider: str
    model: str | None
    provider_called: bool
    retrieved_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    estimated_prompt_tokens: int | None
    provider_ms: float | None = Field(ge=0)
    service_ms: float = Field(ge=0)


class Answered(AnswerMetadata):
    status: Literal['answer'] = 'answer'
    answer: str = Field(min_length=1)
    citations: list[AnswerCitation] = Field(min_length=1)


class Abstained(AnswerMetadata):
    status: Literal['abstain'] = 'abstain'
    reason: AbstentionReason


AnswerResult = Annotated[Answered | Abstained, Field(discriminator='status')]


class AnswerBusyError(RuntimeError):
    """The single in-process generation slot is occupied."""


class AnswerService:
    def __init__(self, retrieval: RetrievalService, *, provider: LLMProvider,
                 counter: TokenCounter, budget: TokenBudget, provider_name: str):
        self.retrieval = retrieval
        self._provider_name = provider_name
        self._lock = Lock()
        self._engine = GroundedRAGEngine(
            provider=provider, context_builder=retrieval,
            prompt_builder=GroundedAnswerPromptBuilder(),
            token_budget_manager=TokenBudgetManager(counter), token_budget=budget)

    def answer(self, request: AnswerRequest) -> AnswerResult:
        started = perf_counter()
        if not self._lock.acquire(blocking=False):
            raise AnswerBusyError('answer generation busy')
        try:
            trace = self._engine.answer_with_trace(request.query, mode=request.mode, k=request.k)
            common = dict(
                index_id=self.retrieval.index_id,
                corpus_fingerprint_sha256=self.retrieval.corpus_fingerprint_sha256,
                mode=request.mode, k=request.k, provider=self._provider_name,
                model=trace.response.model if trace.response else None,
                provider_called=trace.request is not None,
                retrieved_count=len(trace.retrieved_evidence.items),
                selected_count=len(trace.selected_evidence.items),
                estimated_prompt_tokens=(trace.budget_report.estimated_prompt_tokens
                                         if trace.budget_report else None),
                provider_ms=(trace.provider_latency_seconds * 1000
                             if trace.provider_latency_seconds is not None else None),
            )
            if isinstance(trace.outcome, Abstention):
                return Abstained(**common, reason=trace.outcome.reason,
                                 service_ms=(perf_counter()-started)*1000)
            if not isinstance(trace.outcome, GroundedAnswer):
                raise TypeError('unexpected RAG outcome')
            selected = {e.evidence_id: e for e in trace.selected_evidence.items}
            citations = []
            for c in trace.outcome.citations:
                e = selected[c.evidence_id]
                citations.append(AnswerCitation(
                    evidence_id=c.evidence_id, quote=c.quote, rank=e.rank,
                    chunk_id=e.chunk_id, doc_id=e.doc_id, title=e.title,
                    source=e.source, text=e.text, content_sha256=e.content_sha256,
                    chunk_revision_sha256=e.chunk_revision_sha256,
                    document_revision_sha256=e.document_revision_sha256))
            return Answered(**common, answer=trace.outcome.answer, citations=citations,
                            service_ms=(perf_counter()-started)*1000)
        finally:
            self._lock.release()


def load_configured_answer_service(retrieval: RetrievalService) -> AnswerService | None:
    """Explicit opt-in. Only the existing GPT-OSS/Groq token profile is supported.

    No automatic provider fallback, fake responses, dotenv loading, or probe calls.
    Configuration readiness is not remote provider health.
    """
    name = os.environ.get('EHS_RAG_PROVIDER', '')
    if not name:
        return None
    if name != 'groq':
        raise ValueError('unsupported RAG provider')
    if os.environ.get('EHS_RAG_MODEL') != 'openai/gpt-oss-20b':
        raise ValueError('unsupported RAG model/token profile')
    key = os.environ.get('GROQ_API_KEY', '').strip()
    if not key:
        raise ValueError('missing provider credentials')
    from .llm_groq import GroqLLMProvider
    from .token_budget import GPTOSSHarmonyTokenCounter
    counter = GPTOSSHarmonyTokenCounter()
    return AnswerService(retrieval, provider=GroqLLMProvider(
        api_key=key, model='openai/gpt-oss-20b', timeout=60, max_retries=0),
        counter=counter, budget=TokenBudget(8000, 2048, 512), provider_name='groq')
