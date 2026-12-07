from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from hs.llm import LLMMessage, LLMProviderResponseError, LLMRequest, LLMRateLimitError


REQUEST = LLMRequest((LLMMessage("system", "Rules"), LLMMessage("user", "Evidence")), max_output_tokens=100)


def make_admission(counter=lambda request: 900, **kwargs):
    from hs.llm_admission import GeminiRequestAdmission
    limits = dict(input_token_limit=1000, output_token_limit=200, safety_margin_tokens=100)
    limits.update(kwargs)
    return GeminiRequestAdmission(counter, **limits)


def test_admission_counts_unchanged_request_and_accepts_exact_boundary():
    calls = []
    admission = make_admission(lambda request: calls.append(request) or 900)
    assert admission(REQUEST) is None
    assert calls == [REQUEST]


@pytest.mark.parametrize("count", [901, -1, True, None, 1.5])
def test_admission_rejects_over_budget_or_invalid_count(count):
    with pytest.raises(LLMProviderResponseError):
        make_admission(lambda request: count)(REQUEST)


@pytest.mark.parametrize("cap", [None, 201])
def test_admission_rejects_missing_or_excessive_output_before_count(cap):
    calls = []
    with pytest.raises(LLMProviderResponseError):
        make_admission(calls.append)(LLMRequest(REQUEST.messages, max_output_tokens=cap))
    assert not calls


def test_admission_preserves_typed_count_failure():
    error = LLMRateLimitError("count quota")
    def counter(request):
        raise error
    with pytest.raises(LLMRateLimitError) as caught:
        make_admission(counter)(REQUEST)
    assert caught.value is error


@pytest.mark.parametrize("limits", [{"input_token_limit": True}, {"output_token_limit": 0}, {"safety_margin_tokens": -1}, {"safety_margin_tokens": 1000}])
def test_admission_rejects_invalid_limits(limits):
    with pytest.raises((TypeError, ValueError)):
        make_admission(**limits)


@pytest.mark.parametrize("key", ["GROQ_API_KEY", "GEMINI_API_KEY"])
def test_env_loader_preserves_existing_and_handles_quoted_values(tmp_path, monkeypatch, key):
    from hs.llm_configuration import load_provider_env
    monkeypatch.delenv(key, raising=False)
    p = tmp_path / ".env"
    p.write_text(f"OTHER=value\nexport {key}='fixture-value' # comment\n", encoding="utf-8")
    assert load_provider_env(key, p)
    assert os.environ[key] == "fixture-value"
    monkeypatch.setenv(key, "existing")
    assert load_provider_env(key, p)
    assert os.environ[key] == "existing"


def test_env_loader_rejects_blank_and_unknown_key(tmp_path, monkeypatch):
    from hs.llm_configuration import load_provider_env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = tmp_path / ".env"
    p.write_text("GEMINI_API_KEY='   '\n", encoding="utf-8")
    assert not load_provider_env("GEMINI_API_KEY", p)
    with pytest.raises(ValueError):
        load_provider_env("OTHER", p)


def test_redaction_removes_both_provider_secrets(monkeypatch):
    from hs.llm_configuration import redact_provider_secrets
    monkeypatch.setenv("GROQ_API_KEY", "short-key")
    monkeypatch.setenv("GEMINI_API_KEY", "short-key-long")
    assert redact_provider_secrets("short-key-long and short-key") == "[REDACTED] and [REDACTED]"
