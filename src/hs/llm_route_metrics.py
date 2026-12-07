"""Aggregate recorded routing outcomes without inventing HTTP attempts or usage.

Only latest claim records are accepted; fold the checkpoint before calling.
A returned provider response is not equivalent to a validated RAG prediction.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


_PROVIDERS = ("groq", "gemini")
_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def summarize_provider_routes(records: Sequence[Mapping[str, Any]], *, require_route: bool = False) -> dict[str, Any]:
    """Summarize explicit route traces; leave legacy untraced records unattributed."""
    providers = {
        name: {
            "route_outcomes": dict.fromkeys(("completed", "error", "skipped", "blocked"), 0),
            "completed_claim_ids": [],
            "response_returned_but_claim_failed": 0,
            "accepted_response_usage": dict.fromkeys(_USAGE_FIELDS),
            "accepted_response_usage_reported_claims": dict.fromkeys(_USAGE_FIELDS, 0),
            "route_elapsed_reported": 0,
            "route_elapsed_seconds_sum": 0.0,
        }
        for name in _PROVIDERS
    }
    report = {
        "scope": "latest_claim_records_only",
        "attempt_unit": "route_outcome_not_http_send",
        "providers": providers,
        "traced_terminal_claims": 0,
        "untraced_terminal_claims": 0,
        "interrupted_claims": 0,
        "completed_without_provider_response": 0,
        "fallback_attempted_claims": 0,
        "fallback_blocked_claims": 0,
        "fallback_completed_claims": 0,
        "fallback_reasons": {},
    }
    seen = set()
    for row in records:
        if not isinstance(row, Mapping) or "claim_id" not in row:
            raise ValueError("route record must have a claim ID")
        key = row["claim_id"]
        if isinstance(key, bool) or not isinstance(key, (str, int)) or not str(key).strip() or str(key) in seen:
            raise ValueError("route records require unique valid claim IDs")
        seen.add(str(key))
        status = row.get("status")
        if status == "started":
            report["interrupted_claims"] += 1
            continue
        if status not in ("completed", "error"):
            raise ValueError("invalid route record status")
        trace = row.get("provider_route")
        if trace is None:
            if require_route:
                raise ValueError("mixed terminal record lacks provider route")
            report["untraced_terminal_claims"] += 1
            continue
        if not isinstance(trace, Mapping) or trace.get("primary_provider") != "groq":
            raise ValueError("invalid provider route metadata")
        attempts = trace.get("provider_attempts")
        if not isinstance(attempts, list) or len(attempts) > 2:
            raise ValueError("invalid provider route attempts")
        actual = trace.get("actual_provider")
        if actual is not None and actual not in _PROVIDERS:
            raise ValueError("invalid actual provider in route")
        pairs = []
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise ValueError("invalid provider route attempt")
            provider, outcome = attempt.get("provider"), attempt.get("status")
            if provider not in _PROVIDERS or outcome not in ("completed", "error", "skipped", "blocked"):
                raise ValueError("invalid provider route outcome")
            pairs.append((provider, outcome))
            group = providers[provider]
            group["route_outcomes"][outcome] += 1
            elapsed = attempt.get("elapsed_seconds")
            if elapsed is not None:
                if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("invalid provider route elapsed time")
                group["route_elapsed_reported"] += 1
                group["route_elapsed_seconds_sum"] += elapsed
        if pairs and (pairs[0][0] != "groq" or pairs[0][1] not in ("completed", "error", "skipped")):
            raise ValueError("invalid primary provider route")
        if len(pairs) == 2 and (pairs[0][1] not in ("error", "skipped") or pairs[1][0] != "gemini" or pairs[1][1] not in ("completed", "error", "blocked")):
            raise ValueError("invalid fallback provider route")
        # An internal failure during admission may leave only a failed/skipped
        # primary trace. Do not manufacture a secondary route in that case.
        successes = [p for p, s in pairs if s == "completed"]
        if successes != ([] if actual is None else [actual]):
            raise ValueError("actual provider disagrees with route outcomes")
        response = row.get("response")
        if actual is not None:
            if not isinstance(response, Mapping):
                raise ValueError("successful provider route lacks its response record")
            recorded_model = attempts[-1].get("model")
            if recorded_model is not None and response.get("model") != recorded_model:
                raise ValueError("response model disagrees with provider route")
        elif response is not None:
            raise ValueError("response record lacks its successful provider route")
        fallback_attempted = any(p == "gemini" and s in ("completed", "error") for p, s in pairs)
        if trace.get("fallback_used") is not fallback_attempted:
            raise ValueError("fallback flag disagrees with provider route")
        reason = trace.get("fallback_reason")
        if reason is not None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("invalid fallback route reason")
            reasons = report["fallback_reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1
        if len(pairs) == 2 and reason is None:
            raise ValueError("missing fallback route reason")
        report["traced_terminal_claims"] += 1
        report["fallback_attempted_claims"] += int(fallback_attempted)
        report["fallback_blocked_claims"] += int(("gemini", "blocked") in pairs)
        if status == "completed":
            if actual is None:
                if pairs or row.get("response") is not None:
                    raise ValueError("completed claim has no successful provider route")
                report["completed_without_provider_response"] += 1
                continue
            group = providers[actual]
            group["completed_claim_ids"].append(key)
            report["fallback_completed_claims"] += int(actual == "gemini")
            usage = row.get("provider_usage")
            if usage is not None:
                if not isinstance(usage, Mapping):
                    raise ValueError("invalid provider route usage")
                for field in _USAGE_FIELDS:
                    value = usage.get(field)
                    if value is None:
                        continue
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise ValueError("invalid provider route usage")
                    sums = group["accepted_response_usage"]
                    sums[field] = (sums[field] or 0) + value
                    group["accepted_response_usage_reported_claims"][field] += 1
        elif actual is not None:
            providers[actual]["response_returned_but_claim_failed"] += 1
    for group in providers.values():
        outcomes = group["route_outcomes"]
        sent = outcomes["completed"] + outcomes["error"]
        group["generation_routes_with_outcome"] = sent
        group["response_return_rate"] = outcomes["completed"] / sent if sent else None
        group["validated_claims"] = len(group["completed_claim_ids"])
    return report
