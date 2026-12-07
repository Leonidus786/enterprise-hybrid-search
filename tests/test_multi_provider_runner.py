"""Opt-in multi-provider runner wiring; no network requests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hs.llm import LLMMessage, LLMRateLimitError, LLMRequest, LLMResponse, LLMProviderResponseError
from scripts import run_scifact_rag_eval as runner


REQUEST = LLMRequest((LLMMessage("user", "Evidence"),), max_output_tokens=512)


def mixed_args(tmp_path, *extra):
    return runner.build_parser().parse_args([
        "--fallback-model", "fixture-gemini", "--gemini-input-token-limit", "8192",
        "--gemini-output-token-limit", "1024", "--gemini-min-request-interval-seconds", "0",
        "--output", str(tmp_path / "mixed.jsonl"), "--summary", str(tmp_path / "mixed_summary.json"),
        *extra,
    ])


def test_fallback_is_opt_in_and_needs_explicit_limits(tmp_path):
    assert runner._fallback_configuration(runner.build_parser().parse_args([])) is None
    with pytest.raises(ValueError, match="explicit Gemini"):
        runner._fallback_configuration(runner.build_parser().parse_args(["--fallback-model", "fixture"]))
    cfg = runner._fallback_configuration(mixed_args(tmp_path))
    assert cfg["model"] == "fixture-gemini"
    assert cfg["input_token_limit"] == 8192
    assert cfg["policy"] == "groq-gemini-failover-v1"


@pytest.mark.parametrize("extra", [
    ["--fallback-model", " "], ["--gemini-input-token-limit", "0"],
    ["--gemini-output-token-limit", "100"], ["--gemini-safety-margin-tokens", "8192"],
    ["--gemini-min-request-interval-seconds", "nan"], ["--fallback-cooldown-seconds", "0"],
    ["--output", str(runner.DEFAULT_OUTPUT)], ["--summary", str(runner.DEFAULT_SUMMARY)],
])
def test_invalid_fallback_config_rejected_before_env(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(runner, "load_groq_env", lambda _: pytest.fail("credentials loaded before validation"))
    with pytest.raises(ValueError):
        runner.run_evaluation(mixed_args(tmp_path, *extra))


def test_missing_gemini_key_fails_before_dataset_load(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_groq_env", lambda _: True)
    monkeypatch.setattr(runner, "load_gemini_env", lambda _: False)
    monkeypatch.setattr(runner, "_read_jsonl", lambda _: pytest.fail("unexpected dataset read"))
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        runner.run_evaluation(mixed_args(tmp_path))


class StubPrimary:
    def __init__(self, **kwargs):
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        raise LLMRateLimitError("fixture quota", status_code=429)


class StubGemini:
    def __init__(self, **kwargs):
        self.counts = []
        self.requests = []
        self.model = kwargs["model"]

    def count_input_tokens(self, request):
        self.counts.append(request)
        return 100

    def complete(self, request):
        self.requests.append(request)
        return LLMResponse('{"evidence":{}}', model=self.model, finish_reason="stop")


def wire(tmp_path, monkeypatch, primary=StubPrimary, fallback=StubGemini, *extra):
    groq = primary()
    gemini = fallback(model="fixture-gemini")
    monkeypatch.setattr(runner, "GroqLLMProvider", lambda **_: groq)
    monkeypatch.setattr(runner, "GeminiLLMProvider", lambda **_: gemini)
    args = mixed_args(tmp_path, *extra)
    routed = runner._build_evaluation_provider(args, runner._fallback_configuration(args))
    return routed, groq, gemini


def test_default_provider_never_constructs_gemini(monkeypatch):
    groq = StubPrimary()
    monkeypatch.setattr(runner, "GroqLLMProvider", lambda **_: groq)
    monkeypatch.setattr(runner, "GeminiLLMProvider", lambda **_: pytest.fail("Gemini unexpectedly constructed"))
    p = runner._build_evaluation_provider(runner.build_parser().parse_args([]), None)
    with pytest.raises(LLMRateLimitError):
        p.complete(REQUEST)
    assert groq.requests == [REQUEST]


def test_mixed_provider_routes_unchanged_request_and_resets_trace(tmp_path, monkeypatch):
    routed, groq, gemini = wire(tmp_path, monkeypatch)
    assert routed.complete(REQUEST).model == "fixture-gemini"
    assert groq.requests == gemini.counts == gemini.requests == [REQUEST]
    trace = routed.route_metadata()
    assert trace["actual_provider"] == "gemini"
    assert trace["fallback_used"] is True
    assert [a["status"] for a in trace["provider_attempts"]] == ["error", "completed"]
    routed.reset_claim()
    assert routed.route_metadata()["provider_attempts"] == []
    assert routed.route_metadata()["actual_provider"] is None
    assert routed.last_request is None and routed.last_response is None
    routed.complete(REQUEST)
    assert len(groq.requests) == 1
    assert routed.route_metadata()["provider_attempts"][0]["status"] == "skipped"


def test_mixed_provider_blocks_over_budget_before_generation(tmp_path, monkeypatch):
    class TooLarge(StubGemini):
        def count_input_tokens(self, request):
            return 8192
    routed, groq, gemini = wire(tmp_path, monkeypatch, StubPrimary, TooLarge)
    with pytest.raises(LLMProviderResponseError, match="budget"):
        routed.complete(REQUEST)
    assert not gemini.requests
    assert routed.route_metadata()["provider_attempts"][-1]["status"] == "blocked"
    assert routed.route_metadata()["actual_provider"] is None


def test_gemini_count_and_generation_share_pacing(tmp_path, monkeypatch):
    t = [0.0]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        t[0] += seconds
    monkeypatch.setattr(runner.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    routed, groq, gemini = wire(tmp_path, monkeypatch, StubPrimary, StubGemini,
                                "--gemini-min-request-interval-seconds", "3")
    routed.complete(REQUEST)
    routed.complete(REQUEST)
    assert sleeps == [3.0, 3.0, 3.0]
    assert len(groq.requests) == 1


def test_terminal_secondary_rate_limit_never_retries_entire_route(tmp_path, monkeypatch):
    class LimitedGemini(StubGemini):
        def complete(self, request):
            self.requests.append(request)
            raise LLMRateLimitError("fixture secondary limit", retryable=True, retry_after_seconds=0)
    routed, groq, gemini = wire(tmp_path, monkeypatch, StubPrimary, LimitedGemini)
    with pytest.raises(LLMRateLimitError):
        routed.complete(REQUEST)
    assert len(groq.requests) == 1
    assert len(gemini.counts) == 1
    assert len(gemini.requests) == 2  # secondary's own single bounded retry
    assert routed.route_metadata()["provider_attempts"][-1]["status"] == "error"


@pytest.mark.parametrize("prompt_profile", ["legacy-v1", "evidence-review-v2"])
@pytest.mark.parametrize("transport_failure", [False, True])
def test_runner_persists_mixed_route_and_no_stale_trace(tmp_path, monkeypatch, transport_failure, prompt_profile):
    claims = [{"id": i, "claim": f"Claim {i}", "evidence": {}} for i in (1, 2, 3)]
    claims_path = tmp_path / "claims.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    claims_path.write_text("".join(json.dumps(row) + "\n" for row in claims), encoding="utf-8")
    corpus_path.write_text(json.dumps({"doc_id": 100, "title": "Fixture", "abstract": ["A source sentence."], "structured": False}) + "\n", encoding="utf-8")
    args = mixed_args(tmp_path, "--claims", str(claims_path), "--corpus", str(corpus_path), "--prompt-profile", prompt_profile)
    monkeypatch.setattr(runner, "load_groq_env", lambda _: True)
    monkeypatch.setattr(runner, "load_gemini_env", lambda _: True)
    monkeypatch.setattr("hs.models.sentence_embedder", lambda **_: object())

    class FakeCachedEmbedder:
        def __init__(self, *a, **kw):
            self.verified_embedding_identity = {"model_revision": "fixture-revision"}
            self.stats = {}
    class FakePipeline:
        def __init__(self, chunks, *a, **kw):
            self.chunks = list(chunks)
            self.last_timing_ms = {}
        def search(self, query, *, mode, k):
            if query == "Claim 2" and not transport_failure:
                raise RuntimeError("fixture retrieval failure")
            if query == "Claim 3":
                return []
            return [self.chunks[0].chunk_id]
    class FakeTokenCounter:
        def count_messages(self, messages):
            return 1
    monkeypatch.setattr(runner, "CachedEmbedder", FakeCachedEmbedder)
    monkeypatch.setattr(runner, "HybridPipeline", FakePipeline)
    monkeypatch.setattr(runner, "GPTOSSHarmonyTokenCounter", FakeTokenCounter)
    monkeypatch.setattr(runner, "GroqLLMProvider", StubPrimary)
    class OfflineGemini(StubGemini):
        def count_input_tokens(self, request):
            from hs.llm import LLMProviderUnavailableError
            raise LLMProviderUnavailableError("offline count")
    monkeypatch.setattr(runner, "GeminiLLMProvider", OfflineGemini if transport_failure else StubGemini)
    if transport_failure:
        monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    monkeypatch.setattr(runner, "_source_fingerprint", lambda: "a" * 64)
    monkeypatch.setattr(runner, "_git_metadata", lambda: {"commit": "fixture", "working_tree_dirty": True})
    summary = runner.run_evaluation(args)
    assert summary["run_config"]["prompt_profile"] == prompt_profile
    manifest = json.loads(Path(str(args.output) + ".manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_config"]["prompt_profile"] == prompt_profile
    records = runner.read_existing_records(args.output, require_started=True)
    if transport_failure:
        assert summary["counts"]["failed_claims"] == 1
        assert summary["counts"]["pending_claims"] == 2
        assert list(records) == ["1"]
        assert records["1"]["provider_route"]["provider_attempts"][-1]["status"] == "blocked"
        operations = records["1"]["provider_operations"]
        assert [x["operation"] for x in operations] == ["complete"] + ["count_input_tokens"] * 3
        old_bytes = args.output.read_bytes()
        monkeypatch.setattr(runner, "GeminiLLMProvider", StubGemini)
        resumed = runner.run_evaluation(args)
        assert resumed["complete"] is True
        assert args.output.read_bytes().startswith(old_bytes)
        final = runner.read_existing_records(args.output, require_started=True)
        assert final["1"]["attempt"] == 2
        assert final["2"]["attempt"] == final["3"]["attempt"] == 1
        assert final["3"]["provider_operations"] == []
        return
    assert summary["counts"]["completed_claims"] == 2
    assert records["1"]["provider_operations"][-1]["operation"] == "complete"
    assert records["2"]["provider_operations"] == records["3"]["provider_operations"] == []
    assert records["1"]["provider_route"]["actual_provider"] == "gemini"
    assert records["1"]["response"]["model"] == "fixture-gemini"
    from hs.chunking import Chunk
    from hs.evidence import Evidence, EvidenceCollection
    from hs.scifact_rag import SciFactPromptBuilder
    import hashlib
    row = records["1"]["selected_evidence"][0]
    evidence = EvidenceCollection((Evidence(row["evidence_id"], row["rank"], Chunk(
        chunk_id=row["chunk_id"], doc_id=row["doc_id"], title=row["title"],
        text="A source sentence.", metadata={"scifact_abstract_sentences": ["A source sentence."]},
    )),))
    messages = SciFactPromptBuilder(profile=prompt_profile).build("Claim 1", evidence)
    expected = hashlib.sha256("\n".join(f"{m.role}:{m.content}" for m in messages).encode()).hexdigest()
    assert records["1"]["prompt_sha256"] == expected
    assert records["2"]["status"] == "error"
    assert records["2"]["provider_route"]["provider_attempts"] == []
    assert records["3"]["status"] == "completed"
    assert records["3"]["provider_route"]["actual_provider"] is None
    assert records["3"]["provider_route"]["provider_attempts"] == []
    assert summary["run_config"]["provider"] == "groq+gemini"
    metrics = summary["provider_route_metrics"]
    assert metrics["providers"]["gemini"]["completed_claim_ids"] == [1]
    assert metrics["providers"]["gemini"]["quality_metrics"]["claim_verdicts"]["accuracy"] == 1.0
    assert metrics["providers"]["groq"]["quality_metrics"] is None
    assert metrics["completed_without_provider_response"] == 1
    assert metrics["untraced_terminal_claims"] == 0
    manifest = json.loads(Path(str(args.output) + ".manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_config"]["fallback"]["model"] == "fixture-gemini"
    args.fallback_model = "different-fixture"
    with pytest.raises(ValueError, match="configuration mismatch"):
        runner.run_evaluation(args)


@pytest.mark.parametrize("operation", ["complete", "count_input_tokens"])
def test_transport_recovery_bounded_and_paced(monkeypatch, operation):
    from hs.llm import LLMProviderUnavailableError, LLMTimeoutError
    t = [0.0]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        t[0] += seconds
    monkeypatch.setattr(runner.time, "monotonic", lambda: t[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    monkeypatch.setattr(runner.random, "uniform", lambda low, high: 0.5)
    calls = []
    response = LLMResponse("ok") if operation == "complete" else 100
    def send(request):
        calls.append(request)
        if len(calls) == 1:
            raise LLMProviderUnavailableError("offline")
        if len(calls) == 2:
            raise LLMTimeoutError("timeout")
        return response
    from types import SimpleNamespace
    provider = runner._TimedProvider(SimpleNamespace(**{operation: send}), min_request_interval_seconds=10)
    assert getattr(provider, operation)(REQUEST) is response
    assert calls == [REQUEST] * 3 and all(q is REQUEST for q in calls)
    assert sleeps == [2.5, 7.5, 4.5, 5.5]
    trace = provider.operation_metadata()
    assert [x["status"] for x in trace] == ["error", "error", "returned"]
    assert [x["error_type"] for x in trace] == ["LLMProviderUnavailableError", "LLMTimeoutError", None]
    assert [x["operation"] for x in trace] == [operation] * 3
    assert [x["retry_wait_seconds"] for x in trace] == [2.5, 4.5, 0.0]
    assert [x["pacing_wait_seconds"] for x in trace] == [0.0, 7.5, 5.5]
    provider.reset_claim()
    assert provider.operation_metadata() == []
    assert getattr(provider, operation)(REQUEST) is response
    assert sleeps[-1] == 10.0


@pytest.mark.parametrize("phase", ["count", "generate"])
def test_exhausted_secondary_transport_never_replays_route(tmp_path, monkeypatch, phase):
    from hs.llm import LLMProviderUnavailableError
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    class OfflineGemini(StubGemini):
        def count_input_tokens(self, request):
            self.counts.append(request)
            if phase == "count":
                raise LLMProviderUnavailableError("offline count")
            return 100
        def complete(self, request):
            self.requests.append(request)
            raise LLMProviderUnavailableError("offline generation")
    routed, groq, gemini = wire(tmp_path, monkeypatch, StubPrimary, OfflineGemini)
    with pytest.raises(LLMProviderUnavailableError):
        routed.complete(REQUEST)
    assert len(groq.requests) == 1
    assert len(gemini.counts) == (3 if phase == "count" else 1)
    assert len(gemini.requests) == (0 if phase == "count" else 3)
    trace = routed.route_metadata()
    assert trace["actual_provider"] is None
    assert trace["provider_attempts"][-1]["status"] == ("blocked" if phase == "count" else "error")
    operations = routed.operation_metadata()
    assert [x["provider"] for x in operations] == ["groq"] + ["gemini"] * (3 if phase == "count" else 4)
    assert operations[-1]["error_type"] == "LLMProviderUnavailableError"
    routed.reset_claim()
    assert routed.operation_metadata() == []
    assert routed.route_metadata()["provider_attempts"] == []


def test_primary_transport_exhaustion_falls_back_after_three_attempts(tmp_path, monkeypatch):
    from hs.llm import LLMProviderUnavailableError
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    class OfflinePrimary(StubPrimary):
        def complete(self, request):
            self.requests.append(request)
            raise LLMProviderUnavailableError("offline")
    routed, groq, gemini = wire(tmp_path, monkeypatch, OfflinePrimary, StubGemini)
    assert routed.complete(REQUEST).model == "fixture-gemini"
    assert len(groq.requests) == 3 and len(gemini.counts) == len(gemini.requests) == 1
    assert all(q is REQUEST for q in groq.requests + gemini.counts + gemini.requests)
    assert [x["provider"] for x in routed.operation_metadata()] == ["groq"] * 3 + ["gemini"] * 2


def test_rate_limit_and_transport_share_total_retry_budget(monkeypatch):
    from hs.llm import LLMProviderUnavailableError
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    class MixedFailure:
        def __init__(self):
            self.calls = 0
        def complete(self, request):
            self.calls += 1
            if self.calls == 1:
                raise LLMRateLimitError("temporary", retryable=True, retry_after_seconds=2)
            raise LLMProviderUnavailableError("offline")
    raw = MixedFailure()
    provider = runner._TimedProvider(raw)
    with pytest.raises(LLMProviderUnavailableError):
        provider.complete(REQUEST)
    assert raw.calls == 3
    assert len(provider.operation_metadata()) == 3
    assert provider.operation_metadata()[-1]["retry_wait_seconds"] == 0


@pytest.mark.parametrize("kind", [ValueError, RuntimeError])
def test_internal_errors_do_not_retry(monkeypatch, kind):
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    class BadProvider:
        def complete(self, request):
            raise kind("internal bug")
    provider = runner._TimedProvider(BadProvider())
    with pytest.raises(kind):
        provider.complete(REQUEST)
    assert len(provider.operation_metadata()) == 1


def test_interrupt_is_never_reported_as_returned_or_retried(monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    class InterruptedProvider:
        def complete(self, request):
            raise KeyboardInterrupt
    provider = runner._TimedProvider(InterruptedProvider())
    with pytest.raises(KeyboardInterrupt):
        provider.complete(REQUEST)
    assert len(provider.operation_metadata()) == 1
    assert provider.operation_metadata()[0]["status"] == "interrupted"
