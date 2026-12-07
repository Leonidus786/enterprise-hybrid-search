"""Deterministic failover policy tests; never construct a real SDK client."""
from __future__ import annotations

import pytest

from hs.llm import (
    LLMAuthenticationError, LLMMessage, LLMProvider, LLMProviderResponseError,
    LLMProviderUnavailableError, LLMRateLimitError, LLMRequest, LLMResponse,
    LLMTimeoutError,
)

REQUEST = LLMRequest((LLMMessage('user', 'Claim and evidence'),), max_output_tokens=512)


class Provider:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def complete(self, request):
        self.calls.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def router(primary, fallback, **kwargs):
    from hs.llm_failover import FailoverLLMProvider
    kwargs.setdefault('admit_fallback', lambda request: None)
    return FailoverLLMProvider(primary, fallback, **kwargs)


def test_primary_success_never_calls_fallback():
    response = LLMResponse('ok', model='primary-model')
    p, f = Provider(response), Provider()
    r = router(p, f)
    assert isinstance(r, LLMProvider)
    assert r.complete(REQUEST) is response
    assert f.calls == []
    assert r.last_provider == 'groq'
    assert r.last_fallback_reason is None
    assert [(a.provider, a.status) for a in r.last_attempts] == [('groq', 'completed')]


@pytest.mark.parametrize('error', [LLMRateLimitError('quota', status_code=429),
    LLMProviderUnavailableError('offline'), LLMTimeoutError('timeout'),
    LLMProviderResponseError('too large', status_code=413)])
def test_eligible_failures_fallback_with_identical_request_and_trace(error):
    response = LLMResponse('ok', model='fallback-model')
    p, f = Provider(error), Provider(response)
    checked = []
    r = router(p, f, admit_fallback=checked.append)
    assert r.complete(REQUEST) is response
    assert p.calls == f.calls == checked == [REQUEST]
    assert r.last_provider == 'gemini'
    assert r.last_fallback_reason == type(error).__name__
    assert [(a.provider, a.status) for a in r.last_attempts] == [('groq', 'error'), ('gemini', 'completed')]
    assert r.last_attempts[0].error_type == type(error).__name__
    assert r.last_attempts[0].status_code == getattr(error, 'status_code', None)
    assert r.last_attempts[1].model == 'fallback-model'


@pytest.mark.parametrize('error', [LLMAuthenticationError('bad key'),
    LLMProviderResponseError('bad request', status_code=400),
    LLMProviderResponseError('malformed response'), ValueError('invalid input'),
    RuntimeError('internal bug')])
def test_noneligible_failure_does_not_fallback(error):
    p, f = Provider(error), Provider()
    r = router(p, f)
    with pytest.raises(type(error)) as caught:
        r.complete(REQUEST)
    assert caught.value is error
    assert f.calls == []
    assert r.last_provider is None


def test_admission_rejection_never_sends_fallback():
    p, f = Provider(LLMRateLimitError('quota')), Provider()
    def reject(request):
        raise LLMProviderResponseError('fallback budget rejected')
    r = router(p, f, admit_fallback=reject)
    with pytest.raises(LLMProviderResponseError, match='budget rejected'):
        r.complete(REQUEST)
    assert f.calls == []
    assert r.last_attempts[-1].status == 'blocked'
    assert r.last_provider is None


def test_both_providers_fail_preserves_terminal_error_and_trace():
    p, f = Provider(LLMRateLimitError('quota')), Provider(LLMTimeoutError('offline'))
    r = router(p, f)
    with pytest.raises(LLMTimeoutError):
        r.complete(REQUEST)
    assert [(a.provider, a.status) for a in r.last_attempts] == [('groq', 'error'), ('gemini', 'error')]
    assert r.last_provider is None


def test_circuit_respects_retry_after_and_recovers():
    t = [0.0]
    p = Provider(LLMRateLimitError('quota', retry_after_seconds=120), LLMResponse('recovered'))
    f = Provider(LLMResponse('first fallback'), LLMResponse('second fallback'))
    r = router(p, f, cooldown_seconds=60, clock=lambda: t[0])
    assert r.complete(REQUEST).text == 'first fallback'
    t[0] = 119
    assert r.complete(REQUEST).text == 'second fallback'
    assert len(p.calls) == 1
    assert r.last_fallback_reason == 'circuit_open'
    assert r.last_attempts[0].status == 'skipped'
    t[0] = 120
    assert r.complete(REQUEST).text == 'recovered'
    assert len(p.calls) == 2
    assert r.last_provider == 'groq'
    assert r.last_fallback_reason is None


def test_413_does_not_open_circuit_for_other_requests():
    p = Provider(LLMProviderResponseError('too large', status_code=413), LLMResponse('ok'))
    f = Provider(LLMResponse('fallback'))
    r = router(p, f)
    r.complete(REQUEST)
    assert r.complete(REQUEST).text == 'ok'
    assert len(p.calls) == 2


def test_primary_truncation_is_not_silently_accepted_or_retried_by_router():
    response = LLMResponse('partial', finish_reason='length')
    p, f = Provider(response), Provider()
    r = router(p, f)
    # The engine owns output validation and rejects this finish reason.
    assert r.complete(REQUEST) is response
    assert f.calls == []


@pytest.mark.parametrize('value', [-1, 0, True, float('inf'), float('nan')])
def test_rejects_invalid_cooldown(value):
    with pytest.raises(ValueError):
        router(Provider(), Provider(), cooldown_seconds=value)


def test_requires_fallback_admission_and_rejects_non_request():
    from hs.llm_failover import FailoverLLMProvider
    with pytest.raises(TypeError):
        FailoverLLMProvider(Provider(), Provider(), admit_fallback=None)
    r = router(Provider(), Provider())
    with pytest.raises(TypeError):
        r.complete(object())


def test_reset_trace_preserves_circuit_state():
    p, f = Provider(LLMRateLimitError('quota')), Provider(LLMResponse('a'), LLMResponse('b'))
    r = router(p, f, clock=lambda: 0.0)
    r.complete(REQUEST)
    r.reset_trace()
    assert r.last_attempts == () and r.last_provider is None and r.last_fallback_reason is None
    assert r.complete(REQUEST).text == 'b'
    assert len(p.calls) == 1
