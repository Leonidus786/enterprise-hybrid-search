"""Offline ASGI tests: no provider keys, model weights or index required."""
import pytest

# Preserve the existing core-only test environment: the API is optional.
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from hs.api import create_app, HealthResponse, ReadinessResponse
from pydantic import ValidationError
from fastapi.testclient import TestClient


def test_health_liveness():
    with TestClient(create_app(lambda: None)) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok",
                            "service": "enterprise-hybrid-search"}
        assert r.headers["cache-control"] == "no-store"


def test_ready_fails_closed():
    with TestClient(create_app(lambda: None)) as client:
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json() == {"ready": False, "reason": "backend_not_configured"}
        assert r.headers["cache-control"] == "no-store"


def test_lifespan_start_and_cleanup():
    app = create_app(lambda: None)
    assert app.state.started is False
    with TestClient(app):
        assert app.state.started is True
    assert app.state.started is False


def test_readiness_without_lifespan():
    app = create_app(lambda: None)
    client = TestClient(app)
    try:
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json()["reason"] == "lifespan_not_started"
    finally:
        client.close()


def test_app_factory_isolation():
    a, b = create_app(lambda: None), create_app(lambda: None)
    with TestClient(a):
        assert a.state.started is True
        assert b.state.started is False


def test_openapi_contract():
    schema = create_app(lambda: None).openapi()
    assert set(schema["paths"]) == {
        "/health",
        "/ready",
        "/v1/search",
        "/v1/compare",
        "/v1/answer",
    }
    assert "200" in schema["paths"]["/health"]["get"]["responses"]
    assert "503" in schema["paths"]["/ready"]["get"]["responses"]
    assert "200" in schema["paths"]["/ready"]["get"]["responses"]


@pytest.mark.parametrize("model,fields", [(HealthResponse, {"status": "bad"}), (HealthResponse, {"secret": "x"}), (ReadinessResponse, {"ready": True, "reason": "backend_not_configured"}), (ReadinessResponse, {"reason": "unknown"})])
def test_schema_rejects_invalid_values(model, fields):
    with pytest.raises(ValidationError):
        model(**fields)


def test_answer_route_validation_and_unavailable_backend():
    with TestClient(create_app(lambda: None)) as client:
        # Invalid requests must be rejected.
        invalid = client.post("/v1/answer", json={})
        assert invalid.status_code == 422

        # Valid requests must not report success when
        # the required backend is unavailable.
        unavailable = client.post(
            "/v1/answer",
            json={
                "query": "Explain protein folding.",
                "mode": "hybrid",
                "k": 5,
            },
        )
        assert unavailable.status_code == 503


@pytest.mark.parametrize("route,body", [("/v1/search", {"query": "hello"}), ("/v1/compare", {"query": "hello", "modes": ["bm25", "dense"]})])
def test_unconfigured_retrieval_returns_503(route, body):
    with TestClient(create_app(lambda: None)) as client:
        assert client.post(route, json=body).status_code == 503
