"""Offline request correlation, redaction and access logging tests."""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import pytest
pytest.importorskip('fastapi')
pytest.importorskip('httpx')
from fastapi import Request
from fastapi.testclient import TestClient
from hs.api import create_app

LOGGER = 'uvicorn.error.ehs_http'


def events(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == LOGGER]


@pytest.mark.parametrize('method,path,body,status', [
    ('GET', '/health', None, 200), ('GET', '/ready', None, 503),
    ('GET', '/openapi.json', None, 200), ('POST', '/v1/answer', {}, 422),
    ('POST', '/v1/answer', {'query':'private-body'}, 503),
    ('POST', '/v1/search', {'query':'private-body'}, 503),
    ('POST', '/v1/compare', {'query':'private-body','modes':['bm25','dense']}, 503),
    ('GET', '/private-path?token=private-query', None, 404),
    ('GET', '/v1/answer', None, 405),
])
def test_correlates_status_and_redacts(caplog, method, path, body, status):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(lambda: None)) as client:
        kwargs = {} if body is None else {'json':body}
        r = client.request(method, path, headers={'X-Request-ID':'private-id',
                          'Authorization':'Bearer private-key'}, **kwargs)
    assert r.status_code == status
    assert re.fullmatch(r'[0-9a-f]{32}', r.headers['x-request-id'])
    event, = events(caplog)
    assert event['request_id'] == r.headers['x-request-id']
    assert event['status_code'] == status and event['method'] == method
    assert event['route'] == ('other' if status == 404 else path)
    assert event['duration_ms'] >= 0 and event['response_completed'] is True
    assert event['outcome'] == 'completed'
    assert 'private-' not in json.dumps(event)


def test_state_and_response_header_are_server_owned(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    app = create_app(lambda: None)
    @app.get('/test-state')
    def route(request: Request):
        from fastapi.responses import JSONResponse
        return JSONResponse({'id':request.state.request_id}, headers={'X-Request-ID':'spoofed'})
    with TestClient(app) as c:
        r = c.get('/test-state', headers={'X-Request-ID':'spoofed'})
    assert r.json()['id'] == r.headers['x-request-id'] == events(caplog)[0]['request_id']
    assert len(r.headers.get_list('x-request-id')) == 1
    assert r.headers['x-request-id'] != 'spoofed'


def test_unhandled_error_is_redacted(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    app = create_app(lambda: None)
    @app.get('/test-failure')
    def route():
        raise RuntimeError('private-exception')
    with TestClient(app) as c:
        r = c.get('/test-failure')
    assert r.status_code == 500 and r.json() == {'detail':'internal_error'}
    event, = events(caplog)
    assert event['request_id'] == r.headers['x-request-id']
    assert event['outcome'] == 'internal_error' and event['status_code'] == 500
    assert 'private-exception' not in caplog.text


def test_concurrent_ids_are_unique(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with TestClient(create_app(lambda: None)) as c:
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: c.get('/health'), range(16)))
    ids = {r.headers['x-request-id'] for r in responses}
    assert len(ids) == 16 and all(r.status_code == 200 for r in responses)
    assert len(events(caplog)) == 16
    assert ids == {e['request_id'] for e in events(caplog)}
