import pytest

from hs.llm import (
    LLMMessage,
    LLMProvider,
    LLMProviderResponseError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
)
from hs.llm_fake import FakeLLMProvider


@pytest.fixture
def llm_request():
    return LLMRequest(
        messages=(LLMMessage(role="user", content="What is RRF?"),),
        temperature=0.0,
    )


def test_fake_provider_returns_configured_responses_in_order(llm_request):
    provider = FakeLLMProvider(["first", LLMResponse(text="second", model="fixture")])

    first = provider.complete(llm_request)
    second = provider.complete(llm_request)

    assert first.text == "first"
    assert first.model == "fake-llm"
    assert first.finish_reason == "stop"
    assert second.text == "second"
    assert second.model == "fixture"
    assert provider.remaining_responses == 0
    assert provider.requests == [llm_request, llm_request]


def test_fake_provider_accepts_one_response(llm_request):
    provider = FakeLLMProvider("deterministic answer")
    assert provider.complete(llm_request).text == "deterministic answer"


def test_fake_provider_is_structurally_an_llm_provider(llm_request):
    provider = FakeLLMProvider("answer")
    assert isinstance(provider, LLMProvider)
    assert provider.complete(llm_request).text == "answer"


def test_fake_provider_exhaustion_is_a_controlled_error(llm_request):
    provider = FakeLLMProvider(["only response"])
    provider.complete(llm_request)

    with pytest.raises(LLMProviderResponseError, match="no remaining"):
        provider.complete(llm_request)
    assert len(provider.requests) == 2


def test_fake_provider_can_inject_provider_unavailable_error(llm_request):
    provider = FakeLLMProvider(error=LLMProviderUnavailableError("offline"))

    with pytest.raises(LLMProviderUnavailableError, match="offline"):
        provider.complete(llm_request)
    assert provider.requests == [llm_request]


def test_fake_provider_rejects_invalid_request_before_recording():
    provider = FakeLLMProvider("answer")
    with pytest.raises(TypeError, match="LLMRequest"):
        provider.complete("not a request")
    assert provider.requests == []


def test_fake_provider_rejects_invalid_configuration():
    with pytest.raises(TypeError, match="sequence"):
        FakeLLMProvider(42)
    with pytest.raises(TypeError, match="str or LLMResponse"):
        FakeLLMProvider([object()])
    with pytest.raises(ValueError, match="not both"):
        FakeLLMProvider(["answer"], error=LLMProviderUnavailableError("offline"))
    with pytest.raises(ValueError, match="model"):
        FakeLLMProvider("answer", model=" ")
