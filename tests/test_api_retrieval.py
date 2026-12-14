"""Real persisted core with deterministic fixture embeddings; no network."""
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi.testclient import TestClient
from hs.api import create_app
from hs.api_retrieval import (SearchRequest, service_from_snapshot, load_configured_service)
from hs.documents import Document
from hs.chunking import chunk_text
from hs.index_store import build_index_snapshot, load_index_snapshot


def vectors(texts):
    m = np.zeros((len(texts), 32), dtype=np.float32)
    for i, text in enumerate(texts):
        for w in re.findall(r'\w+', text.lower()):
            m[i, int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%32] += 1
    return m


@pytest.fixture
def fixture(tmp_path):
    docs = [Document('d1','gradient descent neural networks',source='fixture:ml',title='ML'),
            Document('d2','sourdough bread baking starter'), Document('d3','kubernetes pods scheduling')]
    chunks = [c for d in docs for c in chunk_text(d.doc_id,d.text,size=None,overlap=0,
                 source=d.source,title=d.title,metadata=d.metadata,document_revision_sha256=d.revision_sha256)]
    cfg = {'adapter':'fixture','dimension':32}
    p = tmp_path/'snapshot'
    build_index_snapshot(p,index_id='fixture-index',documents=docs,chunks=chunks,
                         embed_fn=vectors,embedding_model_id='test/fixture',embedding_model_revision='a'*40,
                         embedding_config=cfg,sparse_config={'algorithm':'bm25','version':1})
    snap = load_index_snapshot(p)
    calls=[]
    def query_embed(texts):
        calls.extend(texts)
        return vectors(texts)
    query_embed.model_metadata={'model_id':'test/fixture','resolved_revision':'a'*40,'revision_verified':True}
    query_embed.embedding_config=cfg
    service=service_from_snapshot(snap,query_embed)
    return snap,query_embed,service,calls


def test_ready_and_shutdown(fixture):
    _,_,service,_=fixture
    app=create_app(lambda:service)
    with TestClient(app) as c:
        assert c.get('/ready').json()=={'ready':True,'scope':'retrieval','index_id':'fixture-index','rag_ready':False}
    assert app.state.service is None


@pytest.mark.parametrize('mode',['bm25','dense','hybrid'])
def test_rank_parity_and_provenance(fixture,mode):
    snap,_,service,_=fixture
    with TestClient(create_app(lambda:service)) as c:
        r=c.post('/v1/search',json={'query':'gradient descent','mode':mode,'k':3})
        assert r.status_code==200
        data=r.json()
        assert [h['chunk_id'] for h in data['hits']]==service._pipeline.search('gradient descent',mode=mode,k=3)
        assert data['hits'][0]['doc_id']=='d1'
        assert data['hits'][0]['source']=='fixture:ml'
        assert data['hits'][0]['text']==snap.chunks[0].text
        assert data['hits'][0]['content_sha256']==snap.chunks[0].content_sha256
        assert data['corpus_fingerprint_sha256']==snap.manifest['corpus']['fingerprint_sha256']
        assert data['retrieval_ms']>=0 and data['rerank_ms']==0
        assert 'score' not in data['hits'][0]


def test_compare_matches_individual_search(fixture):
    _,_,service,_=fixture
    with TestClient(create_app(lambda:service)) as c:
        body={'query':'gradient descent','modes':['hybrid','bm25','dense'],'k':2}
        r=c.post('/v1/compare',json=body)
        assert r.status_code==200
        assert [x['mode'] for x in r.json()['results']]==body['modes']
        for x in r.json()['results']:
            s=c.post('/v1/search',json={'query':body['query'],'mode':x['mode'],'k':2}).json()
            assert x['hits']==s['hits']


@pytest.mark.parametrize('body',[{'query':' '},{'query':'x','k':True},{'query':'x','k':'2'},
    {'query':'x','k':0},{'query':'x','k':51},{'query':'x','mode':'hybrid_rerank'},
    {'query':'x','other':1},{'query':'x'*4097}])
def test_bad_search_rejected(fixture,body):
    with TestClient(create_app(lambda:fixture[2])) as c:
        assert c.post('/v1/search',json=body).status_code==422


@pytest.mark.parametrize('modes',[['bm25'],['dense','dense'],['bm25','bogus']])
def test_bad_compare(fixture,modes):
    with TestClient(create_app(lambda:fixture[2])) as c:
        assert c.post('/v1/compare',json={'query':'x','modes':modes}).status_code==422


def test_bad_identity_fails(fixture):
    snap,embed,_,_=fixture
    embed.model_metadata['resolved_revision']='b'*40
    with pytest.raises(ValueError): service_from_snapshot(snap,embed)


def test_only_query_embedded(fixture):
    _,_,service,calls=fixture
    assert calls==['index readiness probe']
    service.search(SearchRequest(query='bread',mode='dense'))
    assert calls==['index readiness probe','bread']


def test_startup_failure_is_redacted():
    def fail(): raise RuntimeError('private secret path')
    with TestClient(create_app(fail)) as c:
        assert c.get('/health').status_code==200
        assert c.get('/ready').json()=={'ready':False,'reason':'backend_initialization_failed'}
        assert c.post('/v1/search',json={'query':'x'}).status_code==503
        assert 'secret' not in c.get('/ready').text


def test_search_failure_is_controlled(fixture,monkeypatch):
    service=fixture[2]
    def fail(*a,**kw): raise RuntimeError('secret')
    monkeypatch.setattr(service._pipeline,'search',fail)
    with TestClient(create_app(lambda:service)) as c:
        r=c.post('/v1/search',json={'query':'x'})
        assert r.status_code==500 and r.json()=={'detail':'retrieval_failed'}


def test_concurrent_queries_preserve_rankings(fixture):
    service=fixture[2]
    def search(q): return service.search(SearchRequest(query=q,mode='dense',k=1)).hits[0].doc_id
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(search,['gradient descent','bread','kubernetes']*4))==['d1','d2','d3']*4


def test_default_loader_no_config(monkeypatch):
    monkeypatch.delenv('EHS_INDEX_ROOT',raising=False)
    assert load_configured_service() is None


def test_default_loader_requires_offline(monkeypatch,tmp_path):
    monkeypatch.setenv('EHS_INDEX_ROOT',str(tmp_path))
    monkeypatch.delenv('HF_HUB_OFFLINE',raising=False)
    with pytest.raises(ValueError,match='offline'): load_configured_service()


def test_configured_active_snapshot_loader(fixture,monkeypatch,tmp_path):
    from hs.index_store import activate_index_snapshot
    import shutil
    snap,embed,_,calls=fixture
    root=tmp_path/'index'
    stage=root/'staging'/'candidate'
    stage.parent.mkdir(parents=True)
    shutil.copytree(snap.path,stage)
    activate_index_snapshot(root,stage)
    monkeypatch.setenv('EHS_INDEX_ROOT',str(root))
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    def loader(model_id,revision):
        assert model_id=='test/fixture' and revision=='a'*40
        return embed
    monkeypatch.setattr('hs.api_retrieval.sentence_embedder',loader)
    with TestClient(create_app()) as c:
        assert c.get('/ready').status_code==200
        assert c.post('/v1/search',json={'query':'bread','mode':'dense','k':1}).json()['hits'][0]['doc_id']=='d2'
    assert calls==['index readiness probe','index readiness probe','bread']
