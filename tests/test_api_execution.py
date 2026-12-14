"""Offline admission/deadline tests; no model downloads or provider calls."""
import asyncio
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

import numpy as np
import pytest
pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi.testclient import TestClient
from hs.api import create_app
from hs.api_execution import ExecutionBusyError, ExecutionDeadlineError, ExecutionLane, ExecutionLimits
from hs.api_answer import AnswerService
from hs.api_retrieval import service_from_snapshot
from hs.chunking import chunk_text
from hs.documents import Document
from hs.index_store import build_index_snapshot, load_index_snapshot
from hs.llm import LLMResponse
from hs.token_budget import TokenBudget


# Local deterministic helpers: no sibling test-module import or sys.path changes.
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


@pytest.mark.parametrize('seconds', [0, -1, float('nan'), float('inf'), True, '10', 601])
def test_invalid_deadline(seconds):
    with pytest.raises(ValueError):
        ExecutionLimits(retrieval_seconds=seconds)
    with pytest.raises(ValueError):
        ExecutionLimits(answer_seconds=seconds)


def test_retrieval_overload_shared_between_search_and_compare(retrieval, monkeypatch):
    entered, release = Event(), Event()
    original = retrieval.search
    def blocked(body):
        entered.set()
        assert release.wait(10)
        return original(body)
    monkeypatch.setattr(retrieval, 'search', blocked)
    with TestClient(create_app(lambda: retrieval)) as client, ThreadPoolExecutor(1) as pool:
        f = pool.submit(client.post, '/v1/search', json={'query':'bread'})
        try:
            assert entered.wait(5)
            for path, body in [('/v1/search', {'query':'x'}), ('/v1/compare', {'query':'x','modes':['bm25','dense']})]:
                r = client.post(path, json=body)
                assert r.status_code == 503 and r.json() == {'detail':'retrieval_busy'}
                assert r.headers['x-request-id']
            assert client.get('/health').status_code == 200
        finally:
            release.set()
        assert f.result(10).status_code == 200
        assert client.post('/v1/compare', json={'query':'bread','modes':['bm25','dense']}).status_code == 200


@pytest.mark.parametrize('path,body,method', [('/v1/search', {'query':'bread'}, 'search'),
    ('/v1/compare', {'query':'bread','modes':['bm25','dense']}, 'compare')])
def test_retrieval_deadline_retains_slot(retrieval, monkeypatch, path, body, method):
    entered, release = Event(), Event()
    original = getattr(retrieval, method)
    def blocked(req):
        entered.set()
        assert release.wait(10)
        return original(req)
    monkeypatch.setattr(retrieval, method, blocked)
    with TestClient(create_app(lambda: retrieval, execution_limits=ExecutionLimits(.2, 75))) as client:
        try:
            r = client.post(path, json=body)
            assert entered.is_set()
            assert r.status_code == 504 and r.json() == {'detail':'service_deadline_exceeded'}
            assert client.post('/v1/search', json={'query':'x'}).json() == {'detail':'retrieval_busy'}
            assert client.get('/health').status_code == 200
        finally:
            release.set()


def test_answer_deadline_retains_slot_and_search_remains_available(retrieval):
    entered, release = Event(), Event()
    calls = []
    class Slow:
        def complete(self, request):
            calls.append(request)
            entered.set()
            assert release.wait(10)
            return LLMResponse(payload())
    app = create_app(lambda: retrieval, answer_factory=factory(Slow()),
                     execution_limits=ExecutionLimits(15, .5))
    with TestClient(app) as client:
        try:
            r = client.post('/v1/answer', json={'query':'gradient descent','k':1})
            assert entered.is_set()
            assert r.status_code == 504 and r.json() == {'detail':'service_deadline_exceeded'}
            assert client.post('/v1/answer', json={'query':'x'}).json() == {'detail':'rag_busy'}
            assert client.post('/v1/search', json={'query':'bread'}).status_code == 200
            assert len(calls) == 1
        finally:
            release.set()
    assert app.state.answer_service is None


@pytest.mark.parametrize('cancel', [False, True])
def test_lane_retains_slot_until_worker_finishes(cancel):
    async def scenario():
        entered, release = Event(), Event()
        def work():
            entered.set()
            assert release.wait(10)
            raise RuntimeError('worker failure after waiter gone')
        lane = ExecutionLane('test', .2 if not cancel else 10)
        task = asyncio.create_task(lane.run(work))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError): await task
            else:
                with pytest.raises(ExecutionDeadlineError): await task
            with pytest.raises(ExecutionBusyError): await lane.run(lambda: 2)
            release.set()
            until = monotonic() + 5
            while True:
                try:
                    assert await lane.run(lambda: 3) == 3
                    break
                except ExecutionBusyError:
                    assert monotonic() < until
                    await asyncio.sleep(.01)
        finally:
            release.set()
            await lane.close()
        with pytest.raises(ExecutionBusyError): await lane.run(lambda: 4)
    asyncio.run(scenario())


def test_worker_timeout_is_not_service_deadline():
    async def scenario():
        lane = ExecutionLane('test', 5)
        def fail(): raise TimeoutError('worker timeout')
        try:
            with pytest.raises(TimeoutError, match='worker timeout'): await lane.run(fail)
        finally:
            await lane.close()
    asyncio.run(scenario())


def test_openapi_declares_retrieval_deadline():
    schema = create_app(lambda: None).openapi()
    for path in ('/v1/search', '/v1/compare', '/v1/answer'):
        assert '504' in schema['paths'][path]['post']['responses']
