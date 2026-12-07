import pytest

from hs.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMUsage,
)


def request(**overrides):
    values = {
        "messages": (
            LLMMessage(role="system", content="Follow the system policy."),
            LLMMessage(role="user", content="Explain hybrid retrieval."),
        ),
        "temperature": 0.0,
        "max_output_tokens": 128,
    }
    values.update(overrides)
    return LLMRequest(**values)


def test_message_accepts_supported_roles_and_plain_text():
    for role in ("system", "developer", "user", "assistant"):
        assert LLMMessage(role=role, content="hello").role == role


@pytest.mark.parametrize("role", ["tool", "function", "", None])
def test_message_rejects_unsupported_roles(role):
    with pytest.raises(ValueError, match="role"):
        LLMMessage(role=role, content="hello")


@pytest.mark.parametrize("content", ["", "  ", None, 123])
def test_message_rejects_empty_or_non_string_content(content):
    with pytest.raises(ValueError, match="content"):
        LLMMessage(role="user", content=content)


def test_request_normalizes_message_list_to_immutable_tuple():
    messages = [LLMMessage(role="user", content="hello")]
    result = LLMRequest(messages=messages)
    messages.append(LLMMessage(role="assistant", content="later"))
    assert isinstance(result.messages, tuple)
    assert len(result.messages) == 1


def test_request_requires_at_least_one_message_and_user_message():
    with pytest.raises(ValueError, match="at least one message"):
        LLMRequest(messages=())
    with pytest.raises(ValueError, match="user message"):
        LLMRequest(messages=(LLMMessage(role="system", content="policy"),))


def test_request_rejects_non_message_items():
    with pytest.raises(TypeError, match="LLMMessage"):
        LLMRequest(messages=("user: hello",))


@pytest.mark.parametrize("temperature", [True, float("nan"), float("inf"), -0.1, 2.1])
def test_request_rejects_invalid_temperature(temperature):
    with pytest.raises((TypeError, ValueError), match="temperature"):
        request(temperature=temperature)


def test_request_accepts_integer_temperature_and_normalizes_to_float():
    assert request(temperature=1).temperature == 1.0


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "10"])
def test_request_rejects_invalid_output_token_limit(limit):
    with pytest.raises(ValueError, match="max_output_tokens"):
        request(max_output_tokens=limit)


def test_request_allows_provider_default_output_limit():
    assert request(max_output_tokens=None).max_output_tokens is None


def test_usage_accepts_consistent_counts_and_unavailable_values():
    assert LLMUsage(prompt_tokens=12, completion_tokens=8, total_tokens=20)
    assert LLMUsage()


def test_usage_rejects_negative_boolean_and_non_integer_counts():
    for value in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            LLMUsage(prompt_tokens=value)


def test_usage_rejects_inconsistent_total():
    with pytest.raises(ValueError, match="total_tokens"):
        LLMUsage(prompt_tokens=12, completion_tokens=8, total_tokens=19)


def test_response_preserves_empty_text_for_later_output_validation():
    response = LLMResponse(text="", model="test-model")
    assert response.text == ""


def test_response_validates_optional_metadata_and_usage():
    assert LLMResponse(
        text="answer",
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        request_id="req-1",
    )
    with pytest.raises(ValueError, match="model"):
        LLMResponse(text="answer", model=" ")
    with pytest.raises(TypeError, match="usage"):
        LLMResponse(text="answer", usage={"prompt_tokens": 1})
