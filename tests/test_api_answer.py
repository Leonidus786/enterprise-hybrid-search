"""Phase 5D offline HTTP integration: real persisted core, fixture vectors, fake LLM."""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi.testclient import TestClient
from hs.api import create_app
from hs.api_answer import AnswerService, load_configured_answer_service
from hs.api_retrieval import service_from_snapshot
from hs.chunking import chunk_text
from hs.documents import Document
from hs.evidence import EvidenceCollection
from hs.index_store import build_index_snapshot, load_index_snapshot
from hs.llm import (LLMAuthenticationError, LLMProviderUnavailableError,
                    LLMRateLimitError, LLMResponse, LLMTimeoutError)
from hs.llm_fake import FakeLLMProvider
from hs.token_budget import TokenBudget


def vectors(texts):
    m = np.zeros((len(texts), 32), dtype=np.float32)
    for i, text in enumerate(texts):
        for w in re.findall(r'\w+', text.lower()):
            m[i, int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%32] += 1
    return m


class FixtureCounter:
    """Deterministic byte-count surrogate, NOT a production tokenizer."""
    def count_messages(self, messages):
        return sum(len(m.content.encode('utf-8')) for m in messages)


@pytest.fixture
def retrieval(tmp_path, monkeypatch):
    monkeypatch.delenv('EHS_RAG_PROVIDER', raising=False)
    docs = [Document('d1','gradient descent neural networks',source='fixture:ml',title='ML'),
            Document('d2','sourdough bread baking starter')]
    chunks = [c for d in docs for c in chunk_text(d.doc_id,d.text,size=None,overlap=0,
              source=d.source,title=d.title,metadata=d.metadata,document_revision_sha256=d.revision_sha256)]
    cfg = {'adapter':'fixture','dimension':32}
    p = tmp_path/'snapshot'
    build_index_snapshot(p,index_id='fixture-index',documents=docs,chunks=chunks,
                         embed_fn=vectors,embedding_model_id='test/fixture',embedding_model_revision='a'*40,
                         embedding_config=cfg,sparse_config={'algorithm':'bm25','version':1})
    def embed(texts): return vectors(texts)
    embed.model_metadata={'model_id':'test/fixture','resolved_revision':'a'*40,'revision_verified':True}
    embed.embedding_config=cfg
    return service_from_snapshot(load_index_snapshot(p),embed)


def factory(provider, budget=TokenBudget(8000,1024,512)):
    return lambda r: AnswerService(r,provider=provider,counter=FixtureCounter(),budget=budget,provider_name='fake')


def payload(eid='E1', quote='gradient descent'):
    return json.dumps({'status':'answer','answer':'Gradient descent.','citations':[{'evidence_id':eid,'quote':quote}]})


def test_answer_provenance_and_readiness(retrieval):
    provider=FakeLLMProvider(payload())
    app=create_app(lambda:retrieval,answer_factory=factory(provider))
    with TestClient(app) as c:
        assert c.get('/ready').json()['rag_ready'] is True
        assert len(provider.requests)==0
        body={'query':'gradient descent','mode':'dense','k':1}
        hit=c.post('/v1/search',json=body).json()['hits'][0]
        r=c.post('/v1/answer',json=body)
        assert r.status_code==200, r.text
        d=r.json(); assert d['status']=='answer' and d['provider']=='fake'
        citation=d['citations'][0]
        assert {k:citation[k] for k in hit}==hit
        assert citation['quote']=='gradient descent' and citation['evidence_id']=='E1'
        assert d['provider_called'] and d['selected_count']==1
        assert r.headers['cache-control']=='no-store'
        assert len(provider.requests)==1
        assert provider.requests[0].temperature==0
    assert app.state.answer_service is None


def test_disabled_keeps_retrieval(retrieval):
    with TestClient(create_app(lambda:retrieval)) as c:
        assert c.get('/ready').json()['rag_ready'] is False
        assert c.post('/v1/answer',json={'query':'x'}).status_code==503
        assert c.post('/v1/search',json={'query':'gradient descent'}).status_code==200
        assert '/v1/answer' in c.get('/openapi.json').json()['paths']


def test_failed_answer_init_keeps_retrieval(retrieval):
    def fail(r): raise RuntimeError('private secret')
    with TestClient(create_app(lambda:retrieval,answer_factory=fail)) as c:
        assert c.get('/ready').status_code==200
        assert c.get('/ready').json()['rag_ready'] is False
        assert c.post('/v1/answer',json={'query':'x'}).json()=={'detail':'rag_backend_unavailable'}


@pytest.mark.parametrize('body',[{'query':' '},{'query':'x','k':True},{'query':'x','k':51},{'query':'x','provider':'groq'},{'query':'x','mode':'rerank'}])
def test_invalid_requests(retrieval,body):
    provider=FakeLLMProvider(payload())
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(provider))) as c:
        assert c.post('/v1/answer',json=body).status_code==422
    assert not provider.requests


@pytest.mark.parametrize('response',[payload('E999'),payload(quote='fabricated quote'),'not json',LLMResponse(payload(),finish_reason='length')])
def test_invalid_provider_response(retrieval,response):
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(FakeLLMProvider(response)))) as c:
        r=c.post('/v1/answer',json={'query':'gradient descent','k':1})
        assert r.status_code==502 and r.json()=={'detail':'invalid_provider_response'}


@pytest.mark.parametrize('error,status',[(LLMTimeoutError('private secret'),504),(LLMProviderUnavailableError('private secret'),503),(LLMAuthenticationError('private secret'),503),(LLMRateLimitError('private secret'),503)])
def test_provider_failure(retrieval,error,status):
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(FakeLLMProvider(error=error)))) as c:
        r=c.post('/v1/answer',json={'query':'gradient descent','k':1})
        assert r.status_code==status and 'private secret' not in r.text


def test_abstain(retrieval):
    p=FakeLLMProvider('{"status":"abstain","reason":"insufficient_evidence"}')
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(p))) as c:
        d=c.post('/v1/answer',json={'query':'gradient descent','k':1}).json()
        assert d['status']=='abstain' and d['reason']=='insufficient_evidence'
        assert 'answer' not in d and 'citations' not in d and d['provider_called']


def test_empty_evidence_short_circuit(retrieval,monkeypatch):
    p=FakeLLMProvider(payload())
    monkeypatch.setattr(retrieval,'build',lambda *a,**kw: EvidenceCollection(()))
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(p))) as c:
        d=c.post('/v1/answer',json={'query':'x'}).json()
        assert d['reason']=='no_retrieved_evidence' and not d['provider_called']
    assert not p.requests


def test_budget_rejection(retrieval):
    p=FakeLLMProvider(payload())
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(p,TokenBudget(100,10)))) as c:
        assert c.post('/v1/answer',json={'query':'gradient descent'}).status_code==413
    assert not p.requests


def test_busy_does_not_block_search(retrieval):
    entered,release=Event(),Event()
    class Slow:
        def complete(self, request):
            entered.set()
            assert release.wait(10)
            return LLMResponse(payload())
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(Slow()))) as c:
        with ThreadPoolExecutor(max_workers=1) as pool:
            f=pool.submit(c.post,'/v1/answer',json={'query':'gradient descent','k':1})
            try:
                assert entered.wait(5)
                assert c.post('/v1/answer',json={'query':'x'}).json()=={'detail':'rag_busy'}
                assert c.post('/v1/search',json={'query':'gradient descent'}).status_code==200
            finally: release.set()
            assert f.result(timeout=10).status_code==200


def test_configuration_rejects_unknown_provider(retrieval,monkeypatch):
    monkeypatch.setenv('EHS_RAG_PROVIDER','fake')
    with pytest.raises(ValueError): load_configured_answer_service(retrieval)


def test_evidence_too_large_abstains_without_provider(retrieval):
    from hs.prompting import GroundedAnswerPromptBuilder
    p=FakeLLMProvider(payload())
    q='gradient descent'
    fixed=FixtureCounter().count_messages(GroundedAnswerPromptBuilder().build(q,EvidenceCollection(())))
    with TestClient(create_app(lambda:retrieval,answer_factory=factory(p,TokenBudget(fixed+10,10)))) as c:
        d=c.post('/v1/answer',json={'query':q,'k':1}).json()
        assert d['reason']=='no_evidence_within_token_budget' and not d['provider_called']
    assert not p.requests


def test_configured_provider_is_explicit_and_no_startup_calls(retrieval,monkeypatch):
    import hs.llm_groq as groq
    import hs.token_budget as budget
    provider=FakeLLMProvider(payload())
    seen={}
    def make(**kwargs):
        seen.update(kwargs)
        return provider
    monkeypatch.setattr(groq,'GroqLLMProvider',make)
    monkeypatch.setattr(budget,'GPTOSSHarmonyTokenCounter',FixtureCounter)
    monkeypatch.setenv('EHS_RAG_PROVIDER','groq')
    monkeypatch.setenv('EHS_RAG_MODEL','openai/gpt-oss-20b')
    monkeypatch.setenv('GROQ_API_KEY','fixture-not-a-real-key')
    with TestClient(create_app(lambda:retrieval)) as c:
        assert c.get('/ready').json()['rag_ready'] is True
        assert not provider.requests
        assert seen['max_retries']==0 and seen['timeout']==60
        assert seen['model']=='openai/gpt-oss-20b'
        assert c.post('/v1/answer',json={'query':'gradient descent','k':1}).status_code==200
    assert len(provider.requests)==1


@pytest.mark.parametrize('model,key',[('wrong','fixture'),('openai/gpt-oss-20b','')])
def test_bad_provider_configuration_fails_closed(retrieval,monkeypatch,model,key):
    monkeypatch.setenv('EHS_RAG_PROVIDER','groq')
    monkeypatch.setenv('EHS_RAG_MODEL',model)
    monkeypatch.setenv('GROQ_API_KEY',key)
    with TestClient(create_app(lambda:retrieval)) as c:
        assert c.get('/ready').json()['rag_ready'] is False
        assert c.post('/v1/answer',json={'query':'x'}).status_code==503
