from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from hs.llm import (
    LLMAuthenticationError,
    LLMProvider,
    LLMProviderResponseError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMRequest,
    LLMTimeoutError,
)
from hs import llm_groq
from hs.llm import LLMMessage


class FakeAPIError(Exception):
    pass


class FakeAPIConnectionError(FakeAPIError):
    pass


class FakeAPITimeoutError(FakeAPIConnectionError):
    pass


class FakeAPIStatusError(FakeAPIError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeRateLimitError(FakeAPIStatusError):
    pass


class FakeGroqClient:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.calls: list[dict] = []
        self.result = None
        self.error: Exception | None = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create_completion)
        )

    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class FakeGroqConstructor:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.client = FakeGroqClient()

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self.client


@pytest.fixture
def fake_sdk(monkeypatch):
    constructor = FakeGroqConstructor()
    sdk = SimpleNamespace(
        Groq=constructor,
        APIError=FakeAPIError,
        APITimeoutError=FakeAPITimeoutError,
        APIConnectionError=FakeAPIConnectionError,
        RateLimitError=FakeRateLimitError,
        APIStatusError=FakeAPIStatusError,
    )
    monkeypatch.setattr(llm_groq, "_load_groq_sdk", lambda: sdk)
    return sdk, constructor


def make_provider(fake_sdk, *, client=None, **kwargs):
    sdk, _ = fake_sdk
    return llm_groq.GroqLLMProvider(
        model="openai/gpt-oss-20b",
        client=client,
        **kwargs,
    )


def make_completion(
    *,
    text="grounded response",
    model="openai/gpt-oss-20b",
    prompt_tokens=12,
    completion_tokens=7,
    total_tokens=19,
    finish_reason="stop",
    request_id="groq-request-123",
):
    usage = None
    if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
    return SimpleNamespace(
        id="chatcmpl-123",
        model=model,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=text),
            )
        ],
        usage=usage,
        x_groq=SimpleNamespace(id=request_id) if request_id else None,
    )


def test_provider_implements_provider_neutral_protocol(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)

    assert isinstance(provider, LLMProvider)


def test_builds_client_from_explicit_key_and_config(fake_sdk):
    _, constructor = fake_sdk

    provider = llm_groq.GroqLLMProvider(
        api_key="test-secret",
        model="openai/gpt-oss-20b",
        timeout=17.5,
        max_retries=3,
    )

    assert provider._client is constructor.client
    assert constructor.kwargs == {
        "api_key": "test-secret",
        "timeout": 17.5,
        "max_retries": 3,
    }


def test_reads_api_key_from_environment(fake_sdk, monkeypatch):
    _, constructor = fake_sdk
    monkeypatch.setenv("GROQ_API_KEY", "env-secret")

    llm_groq.GroqLLMProvider(model="openai/gpt-oss-20b")

    assert constructor.kwargs["api_key"] == "env-secret"


def test_missing_api_key_fails_without_constructing_client(fake_sdk, monkeypatch):
    _, constructor = fake_sdk
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm_groq.GroqLLMProvider(model="openai/gpt-oss-20b")

    assert constructor.kwargs == {}


def test_injected_client_does_not_require_api_key(fake_sdk, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = FakeGroqClient()

    provider = llm_groq.GroqLLMProvider(
        model="openai/gpt-oss-20b", client=client
    )

    assert provider._client is client


@pytest.mark.parametrize("model", ["", "   ", None, 123])
def test_rejects_invalid_model(fake_sdk, model):
    with pytest.raises((TypeError, ValueError)):
        llm_groq.GroqLLMProvider(api_key="secret", model=model)


@pytest.mark.parametrize("timeout", [0, -1, math.inf, math.nan, True, "10"])
def test_rejects_invalid_timeout(fake_sdk, timeout):
    with pytest.raises((TypeError, ValueError)):
        llm_groq.GroqLLMProvider(
            api_key="secret", model="openai/gpt-oss-20b", timeout=timeout
        )


@pytest.mark.parametrize("retries", [-1, True, 1.5, "2"])
def test_rejects_invalid_max_retries(fake_sdk, retries):
    with pytest.raises((TypeError, ValueError)):
        llm_groq.GroqLLMProvider(
            api_key="secret", model="openai/gpt-oss-20b", max_retries=retries
        )


def test_maps_messages_and_request_options_to_groq(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion()
    request = LLMRequest(
        messages=(
            LLMMessage("system", "System rules"),
            LLMMessage("developer", "Developer rules"),
            LLMMessage("user", "Question"),
        ),
        temperature=0.25,
        max_output_tokens=77,
    )

    provider.complete(request)

    assert client.calls == [
        {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "System rules"},
                {"role": "system", "content": "Developer rules"},
                {"role": "user", "content": "Question"},
            ],
            "temperature": 0.25,
            "max_completion_tokens": 77,
        }
    ]


def test_omits_output_token_limit_when_not_configured(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion()

    provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert "max_completion_tokens" not in client.calls[0]


def test_normalizes_completion_and_usage(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion()

    response = provider.complete(
        LLMRequest(messages=(LLMMessage("user", "Question"),))
    )

    assert response.text == "grounded response"
    assert response.model == "openai/gpt-oss-20b"
    assert response.finish_reason == "stop"
    assert response.request_id == "groq-request-123"
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 19


def test_uses_completion_id_when_groq_request_id_is_missing(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion(request_id=None)

    response = provider.complete(
        LLMRequest(messages=(LLMMessage("user", "Question"),))
    )

    assert response.request_id == "chatcmpl-123"


def test_preserves_empty_text_for_later_malformed_output_validation(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion(text="")

    response = provider.complete(
        LLMRequest(messages=(LLMMessage("user", "Question"),))
    )

    assert response.text == ""


@pytest.mark.parametrize("response", [None, SimpleNamespace(choices=[]), SimpleNamespace(choices=None)])
def test_rejects_missing_or_empty_choices(fake_sdk, response):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = response

    with pytest.raises(LLMProviderResponseError):
        provider.complete(
            LLMRequest(messages=(LLMMessage("user", "Question"),))
        )


def test_rejects_non_text_content(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion(text=None)

    with pytest.raises(LLMProviderResponseError):
        provider.complete(
            LLMRequest(messages=(LLMMessage("user", "Question"),))
        )


def test_rejects_inconsistent_usage_as_provider_response_error(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = make_completion(
        prompt_tokens=12, completion_tokens=7, total_tokens=20
    )

    with pytest.raises(LLMProviderResponseError):
        provider.complete(
            LLMRequest(messages=(LLMMessage("user", "Question"),))
        )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (FakeAPITimeoutError("timed out"), LLMTimeoutError),
        (FakeRateLimitError(429), LLMRateLimitError),
        (FakeAPIConnectionError("offline"), LLMProviderUnavailableError),
        (FakeAPIStatusError(401), LLMAuthenticationError),
        (FakeAPIStatusError(403), LLMAuthenticationError),
        (FakeAPIStatusError(408), LLMTimeoutError),
        (FakeAPIStatusError(500), LLMProviderUnavailableError),
        (FakeAPIStatusError(503), LLMProviderUnavailableError),
        (FakeAPIStatusError(400), LLMProviderResponseError),
        (FakeAPIStatusError(404), LLMProviderResponseError),
        (FakeAPIError("response validation failed"), LLMProviderResponseError),
    ],
)
def test_maps_groq_failures_to_provider_neutral_errors(fake_sdk, error, expected):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.error = error

    with pytest.raises(expected):
        provider.complete(
            LLMRequest(messages=(LLMMessage("user", "Question"),))
        )


def test_rate_limit_error_preserves_retry_headers_and_provider_error_details(fake_sdk) -> None:
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    error = FakeRateLimitError(429)
    error.response = SimpleNamespace(headers={
        "retry-after": "5",
        "x-ratelimit-reset-requests": "5s",
        "x-ratelimit-reset-tokens": "10s",
    })
    error.body = {"error": {
        "message": "Rate limit reached for requests per minute",
        "type": "rate_limit_exceeded",
        "code": "rate_limit_exceeded",
    }}
    client.error = error

    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert caught.value.retryable is True
    assert caught.value.retry_after_seconds == 5.0
    assert caught.value.error_code == "rate_limit_exceeded"
    assert caught.value.status_code == 429
    assert "Rate limit reached" in caught.value.provider_message


def test_quota_exhaustion_is_not_marked_retryable(fake_sdk) -> None:
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    error = FakeRateLimitError(429)
    error.response = SimpleNamespace(headers={})
    error.body = {"error": {
        "message": "You exceeded your current quota; check billing and credits",
        "type": "insufficient_quota",
        "code": "insufficient_quota",
    }}
    client.error = error

    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert caught.value.retryable is False
    assert caught.value.retry_after_seconds is None
    assert caught.value.error_code == "insufficient_quota"
    assert "current quota" in caught.value.provider_message


def test_sdk_dependency_error_is_actionable(monkeypatch):
    def missing_sdk():
        raise ImportError("install groq extra")

    monkeypatch.setattr(llm_groq, "_load_groq_sdk", missing_sdk)

    with pytest.raises(ImportError, match="groq"):
        llm_groq.GroqLLMProvider(
            api_key="secret", model="openai/gpt-oss-20b"
        )


def test_default_client_configuration_disables_implicit_sdk_retries(fake_sdk):
    _, constructor = fake_sdk

    llm_groq.GroqLLMProvider(
        api_key="test-secret", model="openai/gpt-oss-20b"
    )

    assert constructor.kwargs["max_retries"] == 0
    assert constructor.kwargs["timeout"] == 60.0


def test_normalizes_response_without_usage_or_groq_metadata(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    client.result = SimpleNamespace(
        id="chatcmpl-fallback",
        model=None,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="answer"),
            )
        ],
        usage=None,
        x_groq=None,
    )

    response = provider.complete(
        LLMRequest(messages=(LLMMessage("user", "Question"),))
    )

    assert response.model == "openai/gpt-oss-20b"
    assert response.usage is None
    assert response.request_id == "chatcmpl-fallback"


def test_rejects_non_llm_request_before_calling_sdk(fake_sdk):
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)

    with pytest.raises(TypeError, match="LLMRequest"):
        provider.complete({"messages": []})

    assert client.calls == []


def test_constructs_real_sdk_client_when_optional_dependency_is_installed():
    sdk = pytest.importorskip("groq")

    provider = llm_groq.GroqLLMProvider(
        api_key="test-key-never-sent",
        model="openai/gpt-oss-20b",
    )

    assert isinstance(provider._client, sdk.Groq)


def test_tpm_rate_limit_with_upgrade_billing_url_is_retryable(fake_sdk) -> None:
    """A transient TPM limit must not become permanent because its help URL says billing."""
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    error = FakeRateLimitError(429)
    error.response = SimpleNamespace(headers={})
    error.body = {"error": {
        "message": (
            "Rate limit reached for model `openai/gpt-oss-20b` on tokens per minute "
            "(TPM): Limit 8000, Used 4699, Requested 4036. Please try again in "
            "5.5125s. Need more tokens? Upgrade to Dev Tier today at "
            "https://console.groq.com/settings/billing"
        ),
        "type": "rate_limit_exceeded",
        "code": "rate_limit_exceeded",
    }}
    client.error = error

    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert caught.value.retryable is True
    assert caught.value.retry_after_seconds == pytest.approx(5.5125)
    assert caught.value.error_code == "rate_limit_exceeded"
    assert caught.value.status_code == 429



def test_tpm_rate_limit_with_40_second_retry_after_is_retryable(fake_sdk) -> None:
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    error = FakeRateLimitError(429)
    error.response = SimpleNamespace(headers={})
    error.body = {
        "error": {
            "message": (
                "Rate limit reached for model openai/gpt-oss-20b on tokens per minute "
                "(TPM): Limit 8000, Used 7000, Requested 5000. Please try again in 40s."
            ),
            "type": "rate_limit_exceeded",
            "code": "rate_limit_exceeded",
        }
    }
    client.error = error

    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert caught.value.retryable is True
    assert caught.value.retry_after_seconds == pytest.approx(40.0)


def test_provider_response_error_preserves_http_413_details(fake_sdk) -> None:
    client = FakeGroqClient()
    provider = make_provider(fake_sdk, client=client)
    error = FakeAPIStatusError(413)
    error.body = {"error": {
        "message": "Request payload exceeds the maximum allowed size.",
        "type": "invalid_request_error",
        "code": "request_too_large",
    }}
    client.error = error

    with pytest.raises(LLMProviderResponseError) as caught:
        provider.complete(LLMRequest(messages=(LLMMessage("user", "Question"),)))

    assert caught.value.status_code == 413
    assert caught.value.error_code == "request_too_large"
    assert caught.value.provider_message == "Request payload exceeds the maximum allowed size."


@pytest.mark.parametrize("kind,expected", [
    ("ConnectError", LLMProviderUnavailableError),
    ("RemoteProtocolError", LLMProviderUnavailableError),
    ("ReadTimeout", LLMTimeoutError),
])
def test_groq_raw_httpx_transport_errors_normalized(fake_sdk, kind, expected):
    httpx = pytest.importorskip("httpx")
    client = FakeGroqClient()
    client.error = getattr(httpx, kind)("private request detail")
    with pytest.raises(expected) as caught:
        make_provider(fake_sdk, client=client).complete(LLMRequest((LLMMessage("user", "Evidence"),)))
    assert kind in str(caught.value)
    assert "private request detail" not in str(caught.value)
