"""Security boundary regression; no network providers or sibling-test imports."""
import asyncio
import json
import logging

import pytest
pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi.testclient import TestClient
from hs.api import create_app
from hs.api_security import RequestSecurityMiddleware, SecurityPolicy, load_security_policy

KEY = 'local-fixture-key-not-a-real-secret-123456'
AUTH = {'Authorization': f'Bearer {KEY}'}


@pytest.mark.parametrize('path,method', [('/ready','GET'),('/v1/search','POST'),
    ('/v1/compare','POST'),('/v1/answer','POST'),('/openapi.json','GET'),
    ('/docs','GET'),('/redoc','GET'),('/unknown','GET')])
def test_protected_routes(path, method):
    with TestClient(create_app(lambda: None, security_policy=SecurityPolicy(key=KEY))) as c:
        response = c.request(method, path)
    assert response.status_code == 401
    assert response.json() == {'detail':'authentication_required'}
    assert response.headers['www-authenticate'] == 'Bearer'
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-request-id']


def test_health_public_and_authorized_requests():
    app = create_app(lambda: None, security_policy=SecurityPolicy(key=KEY))
    with TestClient(app) as c:
        assert c.get('/health').status_code == 200
        assert c.get('/ready', headers=AUTH).status_code == 503
        for path in ('/v1/search','/v1/answer'):
            assert c.post(path, headers=AUTH, json={'query':'test'}).status_code == 503
            assert c.post(path, headers=AUTH, json={}).status_code == 422
        assert c.post('/v1/compare', headers=AUTH, json={'query':'test','modes':['bm25','dense']}).status_code == 503
        assert c.get('/openapi.json', headers=AUTH).status_code == 200
        assert c.get('/docs', headers=AUTH).status_code == 200


@pytest.mark.parametrize('headers', [[('Authorization','Bearer wrong')], [('Authorization',KEY)],
    [('Authorization','Basic '+KEY)], [('Authorization','Bearer '+KEY),('Authorization','Bearer '+KEY)],
    [('Authorization','Bearer '+KEY+' ')], [('Authorization','Bearer '+('x'*len(KEY)))]])
def test_wrong_malformed_and_duplicate_credentials(headers):
    with TestClient(create_app(lambda: None, security_policy=SecurityPolicy(key=KEY))) as c:
        assert c.get('/ready', headers=headers).status_code == 401


def test_authenticated_openapi_contract():
    schema = create_app(lambda: None, security_policy=SecurityPolicy(key=KEY)).openapi()
    assert schema['components']['securitySchemes']['EHSBearer']['scheme'] == 'bearer'
    assert 'security' not in schema['paths']['/health']['get']
    for path in ('/ready','/v1/search','/v1/compare','/v1/answer'):
        op = next(iter(schema['paths'][path].values()))
        assert op['security'] == [{'EHSBearer':[]}]
        assert {'401','400','408','413','415'} <= set(op['responses'])
    assert KEY not in json.dumps(schema)


def test_disabled_mode_contract_and_body_limit():
    app = create_app(lambda: None, security_policy=SecurityPolicy(max_body_bytes=64))
    assert 'securitySchemes' not in app.openapi()['components']
    with TestClient(app) as c:
        assert c.get('/ready').status_code == 503
        r = c.post('/v1/search', json={'query':'x'*100})
        assert r.status_code == 413 and r.json()['detail'] == 'request_body_too_large'


@pytest.mark.parametrize('mode,key', [('required',None),('required','short'),('disabled',KEY),
    ('typo',None),('required',''),('required','a'*31+'é')])
def test_invalid_env_configuration_fails_closed(monkeypatch, mode, key):
    monkeypatch.setenv('EHS_API_AUTH_MODE', mode)
    if key is None:
        monkeypatch.delenv('EHS_API_KEY', raising=False)
    else:
        monkeypatch.setenv('EHS_API_KEY', key)
    with pytest.raises(ValueError) as exc:
        create_app(lambda: None)
    assert not key or key not in str(exc.value)


def test_env_key_enables_auth_without_mode(monkeypatch):
    monkeypatch.delenv('EHS_API_AUTH_MODE', raising=False)
    monkeypatch.setenv('EHS_API_KEY', KEY)
    policy = load_security_policy()
    assert policy.auth_required and KEY not in repr(policy)
    with TestClient(create_app(lambda: None)) as c:
        assert c.get('/ready').status_code == 401
        assert c.get('/ready', headers=AUTH).status_code == 503


def test_no_env_is_local_development(monkeypatch):
    monkeypatch.delenv('EHS_API_AUTH_MODE', raising=False)
    monkeypatch.delenv('EHS_API_KEY', raising=False)
    assert not load_security_policy().auth_required


@pytest.mark.parametrize('kwargs', [{'max_body_bytes':True},{'max_body_bytes':0},
    {'max_body_bytes':1048577},{'body_read_seconds':float('nan')},{'body_read_seconds':0},
    {'body_read_seconds':61}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        SecurityPolicy(**kwargs)


def exercise(headers, frames, *, key=None, limit=8, delay=0):
    """Exercise raw ASGI, including framing which HTTP clients normalize."""
    received, sent, reads = [], [], []
    async def inner(scope, receive, send):
        received.append(await receive())
        await send({'type':'http.response.start','status':200,'headers':[]})
        await send({'type':'http.response.body','body':b'ok'})
    async def receive():
        reads.append(True)
        if delay:
            await asyncio.sleep(delay)
        return frames.pop(0)
    async def send(message):
        sent.append(message)
    scope = {'type':'http','method':'POST','path':'/v1/search','headers':headers}
    asyncio.run(RequestSecurityMiddleware(inner, SecurityPolicy(key=key,max_body_bytes=limit,
        body_read_seconds=.05))(scope,receive,send))
    return received, sent, reads


def frame(body, more=False):
    return {'type':'http.request','body':body,'more_body':more}


@pytest.mark.parametrize('headers,frames,status,detail,read_count', [
    ([(b'content-length',b'9')], [], 413, 'request_body_too_large',0),
    ([(b'content-length',b'-1')], [], 400, 'invalid_content_length',0),
    ([(b'content-length',b'1'),(b'content-length',b'1')], [], 400, 'invalid_content_length',0),
    ([(b'content-length',b'1'),(b'transfer-encoding',b'chunked')], [], 400, 'invalid_content_length',0),
    ([(b'content-length',b'1')], [frame(b'12')], 400, 'invalid_content_length',1),
    ([(b'content-length',b'4')], [frame(b'12')], 400, 'invalid_content_length',1),
    ([], [frame(b'12345',True),frame(b'6789')], 413, 'request_body_too_large',2),
    ([(b'content-encoding',b'gzip')], [], 415, 'unsupported_content_encoding',0),
])
def test_raw_asgi_rejection(headers,frames,status,detail,read_count):
    received,sent,reads = exercise(headers,list(frames))
    assert not received and len(reads) == read_count
    assert sent[0]['status'] == status
    assert json.loads(sent[1]['body']) == {'detail':detail}


def test_chunked_exact_limit_replayed():
    received,sent,reads = exercise([], [frame(b'1234',True),frame(b'5678')])
    assert received == [frame(b'12345678')] and sent[0]['status'] == 200 and len(reads)==2


def test_unauthenticated_body_not_read():
    received,sent,reads = exercise([], [], key=KEY)
    assert not received and not reads and sent[0]['status']==401


def test_body_timeout():
    received,sent,reads = exercise([], [frame(b'12')], delay=.2)
    assert not received and len(reads)==1 and sent[0]['status']==408


def test_disconnected_request_never_reaches_endpoint():
    received,sent,reads = exercise([], [frame(b'12',True),{'type':'http.disconnect'}])
    assert not received and not sent and len(reads)==2


def test_security_error_logs_are_correlated_and_redacted(caplog):
    caplog.set_level(logging.INFO,logger='uvicorn.error.ehs_http')
    with TestClient(create_app(lambda: None, security_policy=SecurityPolicy(key=KEY,max_body_bytes=32))) as c:
        bad = c.post('/v1/search',headers={'Authorization':'Bearer private-invalid-key'},json={'query':'private-body'})
        large = c.post('/v1/search',headers=AUTH,json={'query':'private-body'*100})
    events = [json.loads(r.getMessage()) for r in caplog.records if r.name=='uvicorn.error.ehs_http']
    assert [e['status_code'] for e in events] == [401,413]
    assert [e['request_id'] for e in events] == [bad.headers['x-request-id'],large.headers['x-request-id']]
    assert 'private-' not in caplog.text and KEY not in caplog.text


def test_authenticated_success_and_rejection_never_calls_provider(tmp_path):
    """Real persisted core + fake provider, no neural inference or network."""
    import numpy as np
    from hs.api_answer import AnswerService
    from hs.api_retrieval import service_from_snapshot
    from hs.chunking import chunk_text
    from hs.documents import Document
    from hs.index_store import build_index_snapshot, load_index_snapshot
    from hs.llm_fake import FakeLLMProvider
    from hs.token_budget import TokenBudget
    doc = Document('d1','gradient descent neural networks')
    chunks = chunk_text(doc.doc_id,doc.text,size=None,overlap=0,
        source=doc.source,title=doc.title,metadata=doc.metadata,document_revision_sha256=doc.revision_sha256)
    def embed(texts):
        return np.ones((len(texts),4),dtype=np.float32)
    cfg = {'adapter':'fixture','dimension':4}
    embed.model_metadata = {'model_id':'test/fixture','resolved_revision':'a'*40,'revision_verified':True}
    embed.embedding_config = cfg
    p = tmp_path/'snapshot'
    build_index_snapshot(p,index_id='fixture-security',documents=[doc],chunks=chunks,
        embed_fn=embed,embedding_model_id='test/fixture',embedding_model_revision='a'*40,
        embedding_config=cfg,sparse_config={'algorithm':'bm25','version':1})
    service = service_from_snapshot(load_index_snapshot(p),embed)
    provider = FakeLLMProvider(json.dumps({'status':'answer','answer':'Gradient descent.',
        'citations':[{'evidence_id':'E1','quote':'gradient descent'}]}))
    class Counter:
        def count_messages(self,messages):
            return sum(len(m.content.encode('utf-8')) for m in messages)
    app = create_app(lambda:service,answer_factory=lambda r: AnswerService(r,provider=provider,
        counter=Counter(),budget=TokenBudget(8000,1024,512),provider_name='fake'),
        security_policy=SecurityPolicy(key=KEY))
    body = {'query':'gradient descent','mode':'dense','k':1}
    with TestClient(app) as c:
        assert c.post('/v1/answer',json=body).status_code == 401
        assert not provider.requests
        assert c.post('/v1/search',headers=AUTH,json=body).json()['hits'][0]['doc_id']=='d1'
        r = c.post('/v1/answer',headers=AUTH,json=body)
        assert r.status_code==200, r.text
        assert r.json()['citations'][0]['doc_id']=='d1'
        assert len(provider.requests)==1
