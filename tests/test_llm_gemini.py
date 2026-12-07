from __future__ import annotations

from types import SimpleNamespace

import pytest

from hs import llm_gemini
from hs.llm import (
    LLMAuthenticationError,
    LLMMessage,
    LLMProvider,
    LLMProviderResponseError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMRequest,
)


class FakeGeminiAPIError(Exception):
    def __init__(self, code: int, message: str, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.response = SimpleNamespace(headers={})


class FakeGeminiClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.response = None
        self.error: Exception | None = None
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


@pytest.fixture
def fake_gemini_sdk(monkeypatch):
    client = FakeGeminiClient()
    constructor_calls = []

    def construct_client(**kwargs):
        constructor_calls.append(kwargs)
        return client

    sdk = SimpleNamespace(Client=construct_client)
    errors = SimpleNamespace(APIError=FakeGeminiAPIError)
    monkeypatch.setattr(llm_gemini, "_load_gemini_sdk", lambda: (sdk, errors))
    return client, constructor_calls


def make_provider(fake_gemini_sdk, **kwargs):
    return llm_gemini.GeminiLLMProvider(
        model="gemini-3.8-flash",
        client=fake_gemini_sdk[0],
        **kwargs,
    )


def make_response():
    return SimpleNamespace(
        text='{"answer":"grounded"}',
        model_version="gemini-3.8-flash",
        response_id="gemini-response-123",
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=7,
            total_token_count=19,
        ),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )


def test_provider_implements_provider_neutral_protocol(fake_gemini_sdk) -> None:
    assert isinstance(make_provider(fake_gemini_sdk), LLMProvider)


def test_builds_sdk_client_from_explicit_key_and_timeout(fake_gemini_sdk) -> None:
    _, constructors = fake_gemini_sdk
    llm_gemini.GeminiLLMProvider(
        api_key="test-key",
        model="gemini-3.8-flash",
        timeout=12.5,
    )
    assert constructors == [{
        "api_key": "test-key",
        "http_options": {
            "timeout": 12500,
            "retry_options": {"attempts": 1},
        },
    }]


def test_reads_api_key_from_environment(fake_gemini_sdk, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    _, constructors = fake_gemini_sdk
    llm_gemini.GeminiLLMProvider(model="gemini-3.8-flash")
    assert constructors[0]["api_key"] == "environment-key"


def test_missing_api_key_fails_without_constructing_client(fake_gemini_sdk, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _, constructors = fake_gemini_sdk
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        llm_gemini.GeminiLLMProvider(model="gemini-3.8-flash")
    assert constructors == []


def test_maps_messages_and_normalizes_response(fake_gemini_sdk) -> None:
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    client.response = make_response()
    request = LLMRequest(
        messages=(
            LLMMessage("developer", "Follow the evidence policy."),
            LLMMessage("user", "Question one."),
            LLMMessage("assistant", "Earlier answer."),
            LLMMessage("user", "Question two."),
        ),
        temperature=0.2,
        max_output_tokens=128,
    )

    response = provider.complete(request)

    assert client.calls == [{
        "model": "gemini-3.8-flash",
        "contents": [
            {"role": "user", "parts": [{"text": "Question one."}]},
            {"role": "model", "parts": [{"text": "Earlier answer."}]},
            {"role": "user", "parts": [{"text": "Question two."}]},
        ],
        "config": {
            "temperature": 0.2,
            "max_output_tokens": 128,
            "system_instruction": "Follow the evidence policy.",
        },
    }]
    assert response.text == '{"answer":"grounded"}'
    assert response.model == "gemini-3.8-flash"
    assert response.finish_reason == "stop"
    assert response.request_id == "gemini-response-123"
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 19


def test_maps_api_failures_to_provider_neutral_errors(fake_gemini_sdk) -> None:
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    cases = (
        (FakeGeminiAPIError(401, "bad key"), LLMAuthenticationError),
        (FakeGeminiAPIError(403, "forbidden"), LLMAuthenticationError),
        (FakeGeminiAPIError(429, "resource exhausted", "RESOURCE_EXHAUSTED"), LLMRateLimitError),
        (FakeGeminiAPIError(500, "internal"), LLMProviderUnavailableError),
        (FakeGeminiAPIError(400, "invalid request", "INVALID_ARGUMENT"), LLMProviderResponseError),
    )
    for error, expected in cases:
        client.error = error
        with pytest.raises(expected):
            provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))


def test_preserves_gemini_rate_limit_metadata(fake_gemini_sdk) -> None:
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    client.error = FakeGeminiAPIError(
        429, "Resource exhausted; retry later.", "RESOURCE_EXHAUSTED"
    )
    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))
    assert caught.value.status_code == 429
    assert caught.value.error_code == "RESOURCE_EXHAUSTED"
    assert caught.value.provider_message == "Resource exhausted; retry later."


def test_rejects_malformed_gemini_response(fake_gemini_sdk) -> None:
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    client.response = SimpleNamespace(
        text=None, model_version=None, response_id=None,
        usage_metadata=None, candidates=[],
    )
    with pytest.raises(LLMProviderResponseError):
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))


def test_includes_thinking_tokens_in_completion_usage(fake_gemini_sdk):
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    raw = make_response()
    raw.usage_metadata.thoughts_token_count = 5
    raw.usage_metadata.total_token_count = 24
    client.response = raw
    response = provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 12
    assert response.usage.total_tokens == 24


def test_omits_total_when_tool_usage_breaks_shared_token_invariant(fake_gemini_sdk):
    client, _ = fake_gemini_sdk
    provider = make_provider(fake_gemini_sdk)
    raw = make_response()
    raw.usage_metadata.thoughts_token_count = 5
    raw.usage_metadata.tool_use_prompt_token_count = 3
    raw.usage_metadata.total_token_count = 27
    client.response = raw
    response = provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))
    assert response.usage.completion_tokens == 12
    assert response.usage.total_tokens is None


def test_rejects_invalid_configuration(fake_gemini_sdk) -> None:
    with pytest.raises(ValueError, match="model"):
        llm_gemini.GeminiLLMProvider(api_key="test-key", model=" ")
    with pytest.raises(ValueError, match="timeout"):
        llm_gemini.GeminiLLMProvider(
            api_key="test-key", model="gemini-3.8-flash", timeout=0
        )


@pytest.mark.parametrize("reason", ["MAX_TOKENS", SimpleNamespace(value="MAX_TOKENS")])
def test_normalizes_gemini_truncation_for_rag_validation(fake_gemini_sdk, reason):
    client, _ = fake_gemini_sdk
    raw = make_response()
    raw.candidates[0].finish_reason = reason
    client.response = raw
    response = make_provider(fake_gemini_sdk).complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))
    assert response.finish_reason == "length"


def test_rejects_gemini_safety_finish_even_if_text_present(fake_gemini_sdk):
    client, _ = fake_gemini_sdk
    raw = make_response()
    raw.candidates[0].finish_reason = "SAFETY"
    client.response = raw
    with pytest.raises(LLMProviderResponseError):
        make_provider(fake_gemini_sdk).complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))



def test_count_input_tokens_includes_system_and_user_text_without_generating(fake_gemini_sdk):
    client = fake_gemini_sdk[0]
    calls = []
    client.models.count_tokens = lambda **kwargs: calls.append(kwargs) or SimpleNamespace(total_tokens=42)
    request = LLMRequest((LLMMessage("system", "Rules"), LLMMessage("developer", "Constraints"), LLMMessage("user", "Evidence")))
    provider = make_provider(fake_gemini_sdk)
    assert provider.count_input_tokens(request) == 42
    assert calls == [{"model": provider.model, "contents": [{"role": "user", "parts": [{"text": "Rules\n\nConstraints"}]}, {"role": "user", "parts": [{"text": "Evidence"}]}]}]
    assert client.calls == []


@pytest.mark.parametrize("value", [None, -1, True, 1.5])
def test_count_input_tokens_rejects_invalid_provider_count(fake_gemini_sdk, value):
    client = fake_gemini_sdk[0]
    client.models.count_tokens = lambda **kwargs: SimpleNamespace(total_tokens=value)
    with pytest.raises(LLMProviderResponseError):
        make_provider(fake_gemini_sdk).count_input_tokens(LLMRequest((LLMMessage("user", "Evidence"),)))


def test_count_input_tokens_maps_rate_limit(fake_gemini_sdk):
    def count(**kwargs):
        raise FakeGeminiAPIError(429, "quota", "RESOURCE_EXHAUSTED")
    fake_gemini_sdk[0].models.count_tokens = count
    with pytest.raises(LLMRateLimitError):
        make_provider(fake_gemini_sdk).count_input_tokens(LLMRequest((LLMMessage("user", "Evidence"),)))


@pytest.mark.parametrize("operation", ["complete", "count_input_tokens"])
@pytest.mark.parametrize("kind,expected_name", [
    ("ConnectError", "LLMProviderUnavailableError"),
    ("RemoteProtocolError", "LLMProviderUnavailableError"),
    ("ReadTimeout", "LLMTimeoutError"),
    ("ConnectTimeout", "LLMTimeoutError"),
])
def test_raw_httpx_transport_errors_normalized(fake_gemini_sdk, operation, kind, expected_name):
    httpx = pytest.importorskip("httpx")
    from hs import llm
    client = fake_gemini_sdk[0]
    error = getattr(httpx, kind)("private request detail")
    client.error = error
    def fail(**kwargs):
        raise error
    client.models.count_tokens = fail
    with pytest.raises(getattr(llm, expected_name)) as caught:
        getattr(make_provider(fake_gemini_sdk), operation)(LLMRequest((LLMMessage("user", "Evidence"),)))
    assert kind in str(caught.value)
    assert "private request detail" not in str(caught.value)
    assert ("token count" if operation == "count_input_tokens" else "generation") in str(caught.value)


@pytest.mark.parametrize("operation", ["complete", "count_input_tokens"])
def test_gemini_does_not_convert_local_os_error_into_provider_failure(fake_gemini_sdk, operation):
    client = fake_gemini_sdk[0]
    error = PermissionError("local permission failure")
    client.error = error
    def fail(**kwargs):
        raise error
    client.models.count_tokens = fail
    with pytest.raises(PermissionError) as caught:
        getattr(make_provider(fake_gemini_sdk), operation)(LLMRequest((LLMMessage("user", "Evidence"),)))
    assert caught.value is error


def test_gemini_raw_dns_error_normalized(fake_gemini_sdk):
    import socket
    client = fake_gemini_sdk[0]
    client.error = socket.gaierror(11001, "getaddrinfo failed")
    with pytest.raises(LLMProviderUnavailableError, match="gaierror"):
        make_provider(fake_gemini_sdk).complete(LLMRequest((LLMMessage("user", "Evidence"),)))
