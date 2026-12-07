"""Route accounting uses final claim outcomes, never counts SDK retries as routes."""
import pytest

from hs.human_review import build_human_review_items
from hs.human_review_sampling import select_stratified_human_review_sample


def route(actual=None, attempts=(), reason=None):
    return {"primary_provider": "groq", "actual_provider": actual,
            "fallback_used": any(p == "gemini" and s in ("completed", "error") for p, s in attempts),
            "fallback_reason": reason,
            "provider_attempts": [{"provider": p, "status": s} for p, s in attempts]}


def row(i, status, trace=None, **extra):
    result = {"claim_id": i, "status": status, **extra}
    if trace is not None:
        result["provider_route"] = trace
    return result


def summarize(records, *, require_route=False):
    from hs.llm_route_metrics import summarize_provider_routes
    return summarize_provider_routes(records, require_route=require_route)


def test_route_counts_separate_transport_and_validated_claims():
    records = [
        row(1, "completed", route("groq", [("groq", "completed")]), response={"model": "g"}, provider_usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
        row(2, "completed", route("gemini", [("groq", "error"), ("gemini", "completed")], "LLMRateLimitError"), response={"model": "m"}, provider_usage={"total_tokens": 9}),
        row(3, "error", route("gemini", [("groq", "skipped"), ("gemini", "completed")], "circuit_open"), response={"model": "m"}),
        row(4, "error", route(None, [("groq", "error"), ("gemini", "blocked")], "LLMProviderResponseError")),
        row(5, "completed", route()), row(6, "started"), row(7, "error", route()),
        row(8, "completed", response={"model": "legacy"}),
    ]
    report = summarize(records)
    assert report["scope"] == "latest_claim_records_only"
    assert report["completed_without_provider_response"] == 1
    assert report["untraced_terminal_claims"] == 1
    assert report["interrupted_claims"] == 1
    assert report["fallback_attempted_claims"] == 2
    assert report["fallback_blocked_claims"] == 1
    assert report["fallback_completed_claims"] == 1
    assert report["providers"]["groq"]["route_outcomes"] == {"completed": 1, "error": 2, "skipped": 1, "blocked": 0}
    assert report["providers"]["gemini"]["route_outcomes"] == {"completed": 2, "error": 0, "skipped": 0, "blocked": 1}
    assert report["providers"]["gemini"]["completed_claim_ids"] == [2]
    assert report["providers"]["gemini"]["response_returned_but_claim_failed"] == 1
    assert report["providers"]["groq"]["accepted_response_usage"]["total_tokens"] == 12
    assert report["providers"]["gemini"]["accepted_response_usage"]["prompt_tokens"] is None
    assert report["providers"]["gemini"]["accepted_response_usage"]["total_tokens"] == 9


def test_no_routes_does_not_invent_provider_counts():
    report = summarize([row(1, "completed"), row(2, "error"), row(3, "started")])
    assert report["untraced_terminal_claims"] == 2
    assert report["providers"]["groq"]["completed_claim_ids"] == []
    assert report["providers"]["gemini"]["accepted_response_usage"]["total_tokens"] is None


@pytest.mark.parametrize("trace", [
    route("gemini", [("groq", "completed")]),
    route(None, [("groq", "completed")]),
    route(None, [("other", "error")]),
    route(None, [("groq", "unknown")]),
    route("groq", [("groq", "completed"), ("gemini", "completed")], "invalid"),
    route(None, [("gemini", "blocked")], "invalid"),
    {**route("gemini", [("groq", "error"), ("gemini", "completed")], "reason"), "fallback_used": False},
])
def test_invalid_route_rejected(trace):
    with pytest.raises(ValueError, match="route"):
        summarize([row(1, "error", trace)])


def test_mixed_terminal_requires_trace_but_started_does_not():
    assert summarize([row(1, "started")], require_route=True)["interrupted_claims"] == 1
    with pytest.raises(ValueError, match="route"):
        summarize([row(1, "completed")], require_route=True)


def test_completed_claim_cannot_hide_failed_route():
    with pytest.raises(ValueError, match="route"):
        summarize([row(1, "completed", route(None, [("groq", "error")]))])


def test_successful_route_requires_response_record():
    with pytest.raises(ValueError, match="route"):
        summarize([row(1, "completed", route("groq", [("groq", "completed")]))])


def test_response_model_must_match_route_model():
    trace = route("groq", [("groq", "completed")])
    trace["provider_attempts"][0]["model"] = "actual-model"
    with pytest.raises(ValueError, match="route"):
        summarize([row(1, "completed", trace, response={"model": "wrong-model"})])


def test_human_review_latest_interrupted_excluded_and_reported():
    golds = [{"id": i, "evidence": {}} for i in range(1, 5)]
    records = [row(1, "completed", route(), claim="Claim", prediction={}, selected_evidence=[]), row(2, "started"), row(3, "error")]
    sample = select_stratified_human_review_sample(golds, records, sample_size=1, seed=1)
    assert sample["sampling_manifest"]["eligible_completed_claims"] == 1
    assert sample["sampling_manifest"]["interrupted_claims"] == 1
    assert sample["sampling_manifest"]["error_claims"] == 1
    assert sample["sampling_manifest"]["missing_claims"] == 1
    export = build_human_review_items(records)
    assert export["review_items"] == [{"claim_id": 1, "claim": "Claim", "citations": []}]


def test_human_review_rejects_unfolded_event_stream():
    golds = [{"id": 1, "evidence": {}}]
    records = [row(1, "started"), row(1, "completed")]
    with pytest.raises(ValueError, match="duplicate"):
        select_stratified_human_review_sample(golds, records, sample_size=1, seed=1)
