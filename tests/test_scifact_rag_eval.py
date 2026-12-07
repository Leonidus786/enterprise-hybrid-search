"""Unit tests for safe, resumable SciFact RAG evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_scifact_rag_eval as runner
from scripts.run_scifact_rag_eval import (
    append_jsonl_record,
    build_summary,
    load_groq_env,
    read_existing_records,
)


def _stratified_test_claims():
    rows = []
    for label, count, base in (("SUPPORT", 6, 0), ("CONTRADICT", 4, 100), ("NEI", 4, 200)):
        for offset in range(count):
            evidence = {} if label == "NEI" else {
                str(1000 + base + offset): [{"label": label, "sentences": [0]}]}
            claim_id = base + offset + 1
            rows.append(
                {"id": claim_id, "claim": f"Claim {claim_id}", "evidence": evidence})
    return rows


def test_select_stratified_gold_claims_is_proportional_deterministic_and_ordered():
    from scripts import run_scifact_rag_eval as runner

    golds = _stratified_test_claims()
    selected = runner.select_stratified_gold_claims(
        golds, sample_size=7, seed=42)
    repeated = runner.select_stratified_gold_claims(
        golds, sample_size=7, seed=42)
    assert [row["id"] for row in selected] == [row["id"] for row in repeated]
    assert len(selected) == 7
    labels = ["NEI" if not row["evidence"] else next(iter(row["evidence"].values()))[
        0]["label"] for row in selected]
    assert labels.count("SUPPORT") == 3
    assert labels.count("CONTRADICT") == 2
    assert labels.count("NEI") == 2
    selected_ids = {row["id"] for row in selected}
    assert [row["id"] for row in selected] == [row["id"]
                                               for row in golds if row["id"] in selected_ids]


@pytest.mark.parametrize("sample_size", [0, -1, 15])
def test_select_stratified_gold_claims_rejects_invalid_sample_size(sample_size):
    from scripts import run_scifact_rag_eval as runner

    with pytest.raises(ValueError):
        runner.select_stratified_gold_claims(
            _stratified_test_claims(), sample_size=sample_size, seed=42)


def test_select_stratified_gold_claims_respects_small_class_capacity():
    from scripts import run_scifact_rag_eval as runner

    golds = _stratified_test_claims()
    imbalanced = [row for row in golds if row["id"]
                  in {1, 2, 3, 4, 5, 6, 101, 201}]
    imbalanced.extend({"id": 300 + i, "claim": f"Extra support {i}", "evidence": {
                      str(1300 + i): [{"label": "SUPPORT", "sentences": [0]}]}} for i in range(7))
    selected = runner.select_stratified_gold_claims(
        imbalanced, sample_size=10, seed=42)
    assert len(selected) == 10
    labels = ["NEI" if not row["evidence"] else next(iter(row["evidence"].values()))[
        0]["label"] for row in selected]
    assert labels.count("CONTRADICT") == 1
    assert labels.count("NEI") == 1
    assert labels.count("SUPPORT") == 8


def test_select_stratified_gold_claims_requires_room_for_each_nonempty_class():
    from scripts import run_scifact_rag_eval as runner

    with pytest.raises(ValueError, match="each non-empty"):
        runner.select_stratified_gold_claims(
            _stratified_test_claims(), sample_size=2, seed=42)


def test_parser_exposes_stratified_selection_options():
    from scripts import run_scifact_rag_eval as runner

    defaults = runner.build_parser().parse_args([])
    assert defaults.selection_strategy == "first"
    assert defaults.selection_seed == 42
    configured = runner.build_parser().parse_args(
        ["--max-claims", "10", "--selection-strategy", "stratified", "--selection-seed", "73"])
    assert configured.max_claims == 10
    assert configured.selection_strategy == "stratified"
    assert configured.selection_seed == 73


def test_run_evaluation_requires_max_claims_for_stratified_selection():
    from scripts import run_scifact_rag_eval as runner

    args = runner.build_parser().parse_args(
        ["--selection-strategy", "stratified"])
    with pytest.raises(ValueError, match="requires --max-claims"):
        runner.run_evaluation(args)


def test_attempt_history_reports_retries_recovered_and_final_failures():
    from scripts import run_scifact_rag_eval as runner

    records = [
        {"claim_id": 1, "attempt": 1, "status": "error"},
        {"claim_id": 1, "attempt": 2, "status": "completed"},
        {"claim_id": 2, "attempt": 1, "status": "completed"},
        {"claim_id": 3, "attempt": 1, "status": "error"},
        {"claim_id": 3, "attempt": 2, "status": "error"},
    ]
    metrics = runner.summarize_attempt_history(records)
    assert metrics["total_attempts"] == 5
    assert metrics["claims_with_attempts"] == 3
    assert metrics["claims_retried"] == 2
    assert metrics["retry_attempts"] == 2
    assert metrics["error_attempts"] == 3
    assert metrics["claims_recovered_after_error"] == 1
    assert metrics["recovered_error_attempts"] == 1
    assert metrics["final_error_claims"] == 1


def test_attempt_history_handles_first_attempt_success():
    from scripts import run_scifact_rag_eval as runner

    metrics = runner.summarize_attempt_history([
        {"claim_id": 7, "attempt": 1, "status": "completed"},
    ])
    assert metrics["total_attempts"] == 1
    assert metrics["claims_retried"] == 0
    assert metrics["retry_attempts"] == 0
    assert metrics["claims_recovered_after_error"] == 0
    assert metrics["final_error_claims"] == 0


def test_load_groq_env_reads_key_without_python_dotenv(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local secrets\nOTHER=value\nexport GROQ_API_KEY='test-secret-value'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    loaded = load_groq_env(env_file)

    assert loaded is True
    assert __import__("os").environ["GROQ_API_KEY"] == "test-secret-value"


def test_load_groq_env_does_not_override_existing_process_value(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=file-value\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "process-value")

    assert load_groq_env(env_file) is True
    assert __import__("os").environ["GROQ_API_KEY"] == "process-value"


def test_load_groq_env_returns_false_for_missing_key(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=value\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert load_groq_env(env_file) is False


@pytest.mark.parametrize("schema_version", [None, 1, 3])
def test_read_existing_records_rejects_unsupported_record_schema_version(
    tmp_path, schema_version
) -> None:
    path = tmp_path / "results.jsonl"
    record = {"claim_id": 1, "status": "completed"}
    if schema_version is not None:
        record["schema_version"] = schema_version
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported record schema version"):
        read_existing_records(path)


def test_read_existing_records_loads_claim_ids_for_resume(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"claim_id":1,"status":"completed","schema_version":2}\n'
        '{"claim_id":2,"status":"error","schema_version":2}\n',
        encoding="utf-8",
    )

    records = read_existing_records(path)

    assert set(records) == {"1", "2"}
    assert records["1"]["status"] == "completed"


@pytest.mark.parametrize(
    "contents, message",
    [
        ('not-json\n', "invalid JSON"),
        ('{"status":"completed"}\n', "claim_id"),
        ('{"claim_id":1,"status":"completed","schema_version":2}\n{"claim_id":1,"status":"completed","schema_version":2}\n', "duplicate"),
    ],
)
def test_read_existing_records_rejects_corrupt_or_duplicate_checkpoints(
    tmp_path, contents, message
) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        read_existing_records(path)


def test_read_existing_records_keeps_latest_attempt_and_preserves_legacy_first_attempt(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"claim_id":1,"status":"completed","schema_version":2}\n'
        '{"claim_id":2,"status":"error","schema_version":2}\n'
        '{"claim_id":2,"status":"completed","attempt":2,"schema_version":2}\n',
        encoding="utf-8",
    )

    records = read_existing_records(path)

    assert records["1"]["status"] == "completed"
    assert records["2"]["status"] == "completed"
    assert records["2"]["attempt"] == 2


@pytest.mark.parametrize("second_attempt", [1, 0, -1, True, "2"])
def test_read_existing_records_rejects_invalid_or_repeated_attempt_numbers(
    tmp_path, second_attempt
) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"claim_id":2,"status":"error","schema_version":2}\n'
        + json.dumps({"claim_id": 2, "status": "completed",
                     "attempt": second_attempt, "schema_version": 2})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="attempt|duplicate"):
        read_existing_records(path)


def test_timed_provider_retries_one_transient_rate_limit_with_bounded_delay(monkeypatch) -> None:
    from hs.llm import LLMRateLimitError
    from scripts.run_scifact_rag_eval import _TimedProvider

    class FlakyProvider:
        def __init__(self):
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            if self.calls == 1:
                raise LLMRateLimitError(
                    "temporary rate limit",
                    retryable=True,
                    retry_after_seconds=2.0,
                )
            return "ok"

    sleeps = []
    monkeypatch.setattr(
        "scripts.run_scifact_rag_eval.time.sleep", sleeps.append)
    raw = FlakyProvider()
    provider = _TimedProvider(raw)

    assert provider.complete(object()) == "ok"
    assert raw.calls == 2
    assert sleeps == [2.0]
    assert provider.last_latency_seconds is not None




def test_timed_provider_retries_one_transient_rate_limit_with_40_second_delay(monkeypatch):
    from hs.llm import LLMRateLimitError
    from scripts.run_scifact_rag_eval import _TimedProvider

    class FlakyProvider:
        def __init__(self):
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            if self.calls == 1:
                raise LLMRateLimitError(
                    "temporary rate limit",
                    retryable=True,
                    retry_after_seconds=40.0,
                )
            return "ok"

    sleeps = []
    monkeypatch.setattr("scripts.run_scifact_rag_eval.time.sleep", sleeps.append)
    raw = FlakyProvider()
    provider = _TimedProvider(raw)

    assert provider.complete(object()) == "ok"
    assert raw.calls == 2
    assert sleeps == [40.0]
    assert provider.last_latency_seconds is not None


def test_timed_provider_does_not_retry_non_retryable_or_unbounded_rate_limit(monkeypatch) -> None:
    from hs.llm import LLMRateLimitError
    from scripts.run_scifact_rag_eval import _TimedProvider

    class LimitedProvider:
        def __init__(self, error):
            self.error = error
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            raise self.error

    sleeps = []
    monkeypatch.setattr(
        "scripts.run_scifact_rag_eval.time.sleep", sleeps.append)
    errors = (
        LLMRateLimitError("quota exhausted", retryable=False),
        LLMRateLimitError(
            "delay exceeds bound", retryable=True, retry_after_seconds=61.0
        ),
    )
    for error in errors:
        raw = LimitedProvider(error)
        with pytest.raises(LLMRateLimitError):
            _TimedProvider(raw).complete(object())
        assert raw.calls == 1
    assert sleeps == []


def test_evaluation_defaults_to_separate_v2_checkpoint_and_pinned_embedding_cache() -> None:
    from pathlib import Path
    from scripts.run_scifact_rag_eval import build_parser

    args = build_parser().parse_args([])

    assert args.output == Path("results/scifact_rag_dev_v2.jsonl")
    assert args.summary == Path("results/scifact_rag_dev_v2_summary.json")
    assert args.embedding_revision == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert args.embedding_cache_dir == Path(".cache/embeddings")


def test_append_jsonl_record_appends_one_durable_json_line(tmp_path) -> None:
    path = tmp_path / "nested" / "results.jsonl"

    append_jsonl_record(path, {"claim_id": 7, "status": "completed"})
    append_jsonl_record(path, {"claim_id": 8, "status": "error"})

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["claim_id"] for line in lines] == [7, 8]
    assert path.read_bytes().endswith(b"\n")


def _gold_and_records():
    golds = [
        {"id": 1, "claim": "Claim one", "evidence": {
            "10": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": "Claim two", "evidence": {
            "20": [{"label": "CONTRADICT", "sentences": [1]}]}},
        {"id": 3, "claim": "Claim three", "evidence": {}},
    ]
    records = [
        {"claim_id": 1, "status": "completed", "prediction": {"10": {"label": "SUPPORT", "sentences": [0]}}, "selected_evidence": [{"evidence_id": "ev-10", "rank": 1, "doc_id": "10", "chunk_id": "10:0", "title": "Fixture document", "sentences": [
            {"index": 0, "text": "Fixture sentence."}]}], "elapsed_seconds": 1.0, "provider_usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, "abstention_reason": None},
        {"claim_id": 2, "status": "completed", "prediction": {"20": {"label": "CONTRADICT", "sentences": [1]}}, "selected_evidence": [{"evidence_id": "ev-20", "rank": 1, "doc_id": "20", "chunk_id": "20:0", "title": "Fixture document", "sentences": [
            {"index": 1, "text": "Fixture sentence."}]}], "elapsed_seconds": 2.0, "provider_usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}, "abstention_reason": None},
        {"claim_id": 3, "status": "completed", "prediction": {}, "selected_evidence": [], "elapsed_seconds": 3.0, "provider_usage": {
            "prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34}, "abstention_reason": "insufficient_evidence"},
    ]
    for record in records:
        if record["status"] == "completed":
            record["retrieved_evidence"] = list(record["selected_evidence"])
            record["ordered_evidence"] = list(record["selected_evidence"])
            evidence_ids = [
                item["evidence_id"] for item in record["retrieved_evidence"]
            ]
            record["ordering_report"] = {
                "input_evidence_ids": list(evidence_ids),
                "retained_evidence_ids": list(evidence_ids),
                "deduplicated_evidence_ids": [],
                "source_count": len({
                    item["doc_id"] for item in record["retrieved_evidence"]
                }),
            }
    return golds, records


def test_serialize_evidence_preserves_source_locator() -> None:
    evidence = SimpleNamespace(
        evidence_id='ev-source',
        rank=1,
        doc_id='10',
        chunk_id='10:0',
        title='Source',
        source='https://example.test/source',
        metadata={'scifact_abstract_sentences': ['Evidence sentence.']},
    )
    rows = runner._serialize_evidence(SimpleNamespace(items=[evidence]))
    assert rows[0]['source'] == 'https://example.test/source'


def test_serialize_ordering_report_preserves_id_order() -> None:
    report = SimpleNamespace(
        input_evidence_ids=("ev-2", "ev-1", "ev-3"),
        retained_evidence_ids=("ev-1", "ev-2"),
        deduplicated_evidence_ids=("ev-3",),
        source_count=2,
    )
    assert runner._serialize_ordering_report(report) == {
        "input_evidence_ids": ["ev-2", "ev-1", "ev-3"],
        "retained_evidence_ids": ["ev-1", "ev-2"],
        "deduplicated_evidence_ids": ["ev-3"],
        "source_count": 2,
    }


def _valid_evidence_provenance_fixture():
    retrieved = [
        {"evidence_id": "ev-1", "rank": 1, "doc_id": "10", "chunk_id": "10:0",
            "title": "Source one", "sentences": [{"index": 0, "text": "Shared passage."}]},
        {"evidence_id": "ev-duplicate", "rank": 2, "doc_id": "10", "chunk_id": "10:1",
            "title": "Source one", "sentences": [{"index": 0, "text": "Shared passage."}]},
        {"evidence_id": "ev-2", "rank": 3, "doc_id": "20", "chunk_id": "20:0",
            "title": "Source two", "sentences": [{"index": 0, "text": "Independent passage."}]},
    ]
    ordered = [retrieved[0], retrieved[2]]
    selected = [retrieved[2]]
    report = {
        "input_evidence_ids": ["ev-1", "ev-duplicate", "ev-2"],
        "retained_evidence_ids": ["ev-1", "ev-2"],
        "deduplicated_evidence_ids": ["ev-duplicate"],
        "source_count": 2,
    }
    return retrieved, ordered, report, selected


def test_validate_evidence_provenance_rejects_incorrect_source_count() -> None:
    retrieved, ordered, report, selected = _valid_evidence_provenance_fixture()
    report['source_count'] = 1
    with pytest.raises(ValueError, match='source_count'):
        runner._validate_evidence_provenance(
            retrieved, ordered, report, selected, claim_id=1
        )


def test_validate_evidence_provenance_accepts_valid_ordered_and_selected_subsets():
    retrieved, ordered, report, selected = _valid_evidence_provenance_fixture()
    runner._validate_evidence_provenance(
        retrieved, ordered, report, selected, claim_id=1
    )


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("missing_ordered", "ordered evidence"),
        ("missing_report", "ordering report"),
        ("input_mismatch", "input evidence IDs"),
        ("retained_mismatch", "retained evidence IDs"),
        ("partition_overlap", "partition"),
        ("unknown_ordered", "retrieved evidence"),
        ("tampered_ordered", "retrieved evidence"),
        ("unknown_selected", "ordered evidence"),
        ("tampered_selected", "ordered evidence"),
        ("duplicate_selected", "duplicate"),
        ("selected_reordered", "order"),
    ],
)
def test_validate_evidence_provenance_rejects_invalid_transformations(mutation, error):
    retrieved, ordered, report, selected = _valid_evidence_provenance_fixture()

    if mutation == "missing_ordered":
        ordered = None
    elif mutation == "missing_report":
        report = None
    elif mutation == "input_mismatch":
        report["input_evidence_ids"] = ["ev-1", "ev-2"]
    elif mutation == "retained_mismatch":
        report["retained_evidence_ids"] = ["ev-1"]
    elif mutation == "partition_overlap":
        report["deduplicated_evidence_ids"] = ["ev-1", "ev-duplicate"]
    elif mutation == "unknown_ordered":
        ordered = [*ordered, {"evidence_id": "ev-unknown"}]
        report["retained_evidence_ids"] = ["ev-1", "ev-2", "ev-unknown"]
    elif mutation == "tampered_ordered":
        ordered = [dict(ordered[0], title="Tampered"), ordered[1]]
    elif mutation == "unknown_selected":
        selected = [{"evidence_id": "ev-unknown"}]
    elif mutation == "tampered_selected":
        selected = [dict(selected[0], title="Tampered")]
    elif mutation == "duplicate_selected":
        selected = [ordered[1], ordered[1]]
    elif mutation == "selected_reordered":
        selected = [ordered[1], ordered[0]]

    with pytest.raises(ValueError, match=error):
        runner._validate_evidence_provenance(
            retrieved, ordered, report, selected, claim_id=1
        )


def test_build_summary_reports_attempt_history_metrics() -> None:
    golds, records = _gold_and_records()
    attempt_history = [
        {"claim_id": 1, "attempt": 1, "status": "error"},
        {"claim_id": 1, "attempt": 2, "status": "completed"},
        {"claim_id": 2, "attempt": 1, "status": "completed"},
        {"claim_id": 3, "attempt": 1, "status": "error"},
        {"claim_id": 3, "attempt": 2, "status": "error"},
    ]

    summary = build_summary(
        golds,
        records,
        run_config={},
        attempt_history=attempt_history,
    )

    assert summary["attempt_history"] == {
        "total_attempts": 5,
        "claims_with_attempts": 3,
        "claims_retried": 2,
        "retry_attempts": 2,
        "error_attempts": 3,
        "claims_recovered_after_error": 1,
        "recovered_error_attempts": 1,
        "final_error_claims": 1,
    }


def test_build_summary_reports_official_and_verdict_metrics_with_token_usage() -> None:
    golds, records = _gold_and_records()

    summary = build_summary(golds, records, run_config={"model": "fake-model"})

    assert summary["complete"] is True
    assert summary["counts"] == {
        "total_claims": 3,
        "completed_claims": 3,
        "failed_claims": 0,
        "pending_claims": 0,
        "interrupted_claims": 0,
        "unknown_outcome_claims": 0,
        "incomplete_claims": 0,
        "completion_rate": 1.0,
    }
    assert summary["metrics"]["official"]["abstract_label_only_f1"] == 1.0
    assert summary["metrics"]["official"]["sentence_label_f1"] == 1.0
    assert summary["metrics"]["claim_verdicts"]["accuracy"] == 1.0
    assert summary["metrics"]["claim_verdicts"]["macro_f1"] == 1.0
    assert summary["provider_usage"] == {
        "prompt_tokens": 60,
        "completion_tokens": 9,
        "total_tokens": 69,
    }
    assert summary["abstentions"] == {"insufficient_evidence": 1}


def test_build_summary_marks_partial_runs_and_scores_only_completed_claims() -> None:
    golds, records = _gold_and_records()
    records.append({"claim_id": 4, "status": "error",
                   "error_type": "TimeoutError", "error": "timed out"})

    summary = build_summary(
        golds + [{"id": 4, "claim": "Claim four", "evidence": {}}], records, run_config={})

    assert summary["complete"] is False
    assert summary["counts"]["total_claims"] == 4
    assert summary["counts"]["completed_claims"] == 3
    assert summary["counts"]["failed_claims"] == 1
    assert summary["metrics"]["evaluation_scope"] == "completed_claims_only"
    assert summary["errors"] == [
        {"claim_id": 4, "error_type": "TimeoutError", "error": "timed out"}]


def test_build_summary_reports_abstention_quality_against_gold_nei() -> None:
    golds, records = _gold_and_records()
    summary = build_summary(golds, records, run_config={})
    abstention = summary["metrics"]["abstention"]
    assert abstention["gold_nei_claims"] == 1
    assert abstention["predicted_abstentions"] == 1
    assert abstention["correct_abstentions"] == 1
    assert abstention["false_abstentions"] == 0
    assert abstention["missed_nei"] == 0
    assert abstention["precision"] == 1.0
    assert abstention["recall"] == 1.0
    assert abstention["f1"] == 1.0
    assert abstention["abstention_rate"] == 1 / 3


@pytest.mark.parametrize("prediction", [
    {"99": {"label": "SUPPORT", "sentences": [0]}},
    {"10": {"label": "SUPPORT", "sentences": [1]}},
])
def test_build_summary_rejects_citations_outside_selected_evidence(prediction) -> None:
    golds = [{"id": 1, "claim": "Fixture claim", "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [0]}]}}]
    records = [{
        "claim_id": 1,
        "status": "completed",
        "prediction": prediction,
        "selected_evidence": [{
            "evidence_id": "ev-10",
            "rank": 1,
            "doc_id": "10",
            "chunk_id": "10:0",
            "title": "Fixture document",
            "sentences": [{"index": 0, "text": "Fixture evidence."}],
        }],
    }]
    records[0]["retrieved_evidence"] = list(records[0]["selected_evidence"])
    records[0]["ordered_evidence"] = list(records[0]["selected_evidence"])
    records[0]["ordering_report"] = {
        "input_evidence_ids": ["ev-10"],
        "retained_evidence_ids": ["ev-10"],
        "deduplicated_evidence_ids": [],
        "source_count": 1,
    }
    with pytest.raises(ValueError, match="selected evidence"):
        build_summary(golds, records, run_config={})


def test_build_summary_rejects_selected_evidence_not_present_in_retrieval() -> None:
    golds = [{"id": 1, "claim": "Fixture claim", "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [0]}]}}]
    evidence = {"evidence_id": "ev-10", "rank": 1, "doc_id": "10", "chunk_id": "10:0",
                "title": "Fixture document", "sentences": [{"index": 0, "text": "Fixture evidence."}]}
    records = [{
        "claim_id": 1,
        "status": "completed",
        "prediction": {"10": {"label": "SUPPORT", "sentences": [0]}},
        "retrieved_evidence": [],
        "ordered_evidence": [],
        "ordering_report": {
            "input_evidence_ids": [],
            "retained_evidence_ids": [],
            "deduplicated_evidence_ids": [],
            "source_count": 0,
        },
        "selected_evidence": [evidence],
    }]
    with pytest.raises(ValueError, match="ordered evidence"):
        build_summary(golds, records, run_config={})


def test_build_summary_rejects_tampered_selected_evidence_payload() -> None:
    golds = [{"id": 1, "claim": "Fixture claim", "evidence": {
        "10": [{"label": "SUPPORT", "sentences": [0]}]}}]
    retrieved = {"evidence_id": "ev-10", "rank": 1, "doc_id": "10", "chunk_id": "10:0",
                 "title": "Fixture document", "sentences": [{"index": 0, "text": "Original retrieved sentence."}]}
    selected = {**retrieved,
                "sentences": [{"index": 0, "text": "Tampered sentence."}]}
    records = [{
        "claim_id": 1,
        "status": "completed",
        "prediction": {"10": {"label": "SUPPORT", "sentences": [0]}},
        "retrieved_evidence": [retrieved],
        "ordered_evidence": [retrieved],
        "ordering_report": {
            "input_evidence_ids": ["ev-10"],
            "retained_evidence_ids": ["ev-10"],
            "deduplicated_evidence_ids": [],
            "source_count": 1,
        },
        "selected_evidence": [selected],
    }]
    with pytest.raises(ValueError, match="does not match ordered evidence"):
        build_summary(golds, records, run_config={})


def test_build_summary_reports_sentence_level_citation_support() -> None:
    golds, records = _gold_and_records()
    summary = build_summary(golds, records, run_config={})
    metrics = summary["metrics"]["citation_support"]
    assert metrics["gold_citations"] == 2
    assert metrics["predicted_citations"] == 2
    assert metrics["supported_citations"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_citation_support_counts_wrong_label_and_non_gold_sentences_as_unsupported() -> None:
    golds, records = _gold_and_records()
    first = records[0]
    first["selected_evidence"][0]["sentences"].append(
        {"index": 1, "text": "Non-gold sentence."})
    first["retrieved_evidence"] = list(first["selected_evidence"])
    first["ordered_evidence"] = list(first["selected_evidence"])
    first["prediction"]["10"]["sentences"] = [0, 1]
    records[1]["prediction"]["20"]["label"] = "SUPPORT"
    summary = build_summary(golds, records, run_config={})
    metrics = summary["metrics"]["citation_support"]
    assert metrics["gold_citations"] == 2
    assert metrics["predicted_citations"] == 3
    assert metrics["supported_citations"] == 1
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == pytest.approx(1 / 2)
    assert metrics["f1"] == pytest.approx(0.4)


def test_provider_response_error_metadata_is_serialized_for_error_record() -> None:
    from hs.llm import LLMProviderResponseError
    from scripts.run_scifact_rag_eval import _serialize_llm_error

    error = LLMProviderResponseError(
        "Groq rejected the request with HTTP 413.",
        status_code=413,
        error_code="request_too_large",
        provider_message="Request payload exceeds the maximum allowed size.",
    )

    assert _serialize_llm_error(error) == {
        "provider_response_error": {
            "status_code": 413,
            "error_code": "request_too_large",
            "provider_message": "Request payload exceeds the maximum allowed size.",
        }
    }


def test_build_summary_preserves_provider_response_error_metadata() -> None:
    golds, records = _gold_and_records()
    metadata = {
        "status_code": 413,
        "error_code": "request_too_large",
        "provider_message": "Request payload exceeds the maximum allowed size.",
    }
    records.append({
        "claim_id": 4,
        "status": "error",
        "error_type": "LLMProviderResponseError",
        "error": "Groq rejected the request with HTTP 413.",
        "provider_response_error": metadata,
    })

    summary = build_summary(
        golds + [{"id": 4, "claim": "Claim four", "evidence": {}}],
        records,
        run_config={},
    )

    assert summary["errors"][-1]["provider_response_error"] == metadata


def _ensure_checkpoint_manifest(*args, **kwargs):
    from scripts import run_scifact_rag_eval as runner

    return runner.ensure_checkpoint_manifest(*args, **kwargs)


def test_checkpoint_manifest_is_created_for_new_experiment(tmp_path) -> None:
    checkpoint = tmp_path / "experiment.jsonl"
    config = {"model": "gemini-test",
              "retrieval_mode": "hybrid", "retrieval_k": 10}

    manifest = _ensure_checkpoint_manifest(checkpoint, config)

    manifest_path = Path(str(checkpoint) + ".manifest.json")
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["schema_version"] == 1
    assert manifest["run_config"] == config
    assert len(manifest["fingerprint_sha256"]) == 64
    assert not Path(str(manifest_path) + ".tmp").exists()


def test_matching_checkpoint_manifest_allows_resume(tmp_path) -> None:
    checkpoint = tmp_path / "experiment.jsonl"
    config = {"model": "gemini-test",
              "retrieval_mode": "hybrid", "retrieval_k": 10}
    first = _ensure_checkpoint_manifest(checkpoint, config)
    checkpoint.write_text(
        '{"claim_id":1,"attempt":1,"status":"completed","prediction":{}}\n',
        encoding="utf-8",
    )

    resumed = _ensure_checkpoint_manifest(
        checkpoint,
        {"retrieval_k": 10, "retrieval_mode": "hybrid", "model": "gemini-test"},
    )

    assert resumed["fingerprint_sha256"] == first["fingerprint_sha256"]


def test_checkpoint_manifest_rejects_changed_experiment_config(tmp_path) -> None:
    checkpoint = tmp_path / "experiment.jsonl"
    _ensure_checkpoint_manifest(
        checkpoint,
        {"model": "gemini-test", "retrieval_mode": "hybrid"},
    )
    checkpoint.write_text(
        '{"claim_id":1,"attempt":1,"status":"completed","prediction":{}}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="config|fingerprint|mismatch"):
        _ensure_checkpoint_manifest(
            checkpoint,
            {"model": "different-model", "retrieval_mode": "hybrid"},
        )


def test_nonempty_legacy_checkpoint_without_manifest_is_rejected(tmp_path) -> None:
    checkpoint = tmp_path / "legacy.jsonl"
    checkpoint.write_text(
        '{"claim_id":1,"attempt":1,"status":"completed","prediction":{}}\\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="manifest|legacy|provenance"):
        _ensure_checkpoint_manifest(checkpoint, {"model": "gemini-test"})


def test_corrupt_checkpoint_manifest_is_rejected(tmp_path) -> None:
    checkpoint = tmp_path / "experiment.jsonl"
    checkpoint.write_text(
        '{"claim_id":1,"attempt":1,"status":"completed","prediction":{}}\\n',
        encoding="utf-8",
    )
    manifest_path = Path(str(checkpoint) + ".manifest.json")
    manifest_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="manifest|JSON|corrupt"):
        _ensure_checkpoint_manifest(checkpoint, {"model": "gemini-test"})


def test_run_evaluation_rejects_manifest_mismatch_before_checkpoint_read_or_provider_init(
    tmp_path, monkeypatch
) -> None:
    from scripts import run_scifact_rag_eval as runner

    claims_path = tmp_path / "claims.jsonl"
    claims_path.write_text("{}\n", encoding="utf-8")
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text("{}\n", encoding="utf-8")
    checkpoint = tmp_path / "experiment.jsonl"
    checkpoint.write_text(
        '{"claim_id":1,"attempt":1,"status":"completed","prediction":{}}\n',
        encoding="utf-8",
    )
    summary_path = tmp_path / "summary.json"

    args = runner.build_parser().parse_args([
        "--claims", str(claims_path),
        "--corpus", str(corpus_path),
        "--output", str(checkpoint),
        "--summary", str(summary_path),
        "--max-claims", "1",
        "--selection-strategy", "stratified",
        "--selection-seed", "73",
    ])

    monkeypatch.setattr(runner, "load_groq_env", lambda _path: True)
    monkeypatch.setattr(
        runner,
        "_read_jsonl",
        lambda _path: [{"id": 1, "claim": "A test claim.", "evidence": {}}],
    )
    monkeypatch.setattr(
        runner.SciFactCorpusLoader,
        "load",
        lambda self, _path: [],
    )
    monkeypatch.setattr("hs.models.sentence_embedder",
                        lambda **_kwargs: object())

    class FakeCachedEmbedder:
        def __init__(self, *_args, **_kwargs):
            self.verified_embedding_identity = {
                "model_revision": "fake-revision"}
            self.stats = {}

    monkeypatch.setattr(runner, "CachedEmbedder", FakeCachedEmbedder)
    monkeypatch.setattr(runner, "HybridPipeline",
                        lambda *_args, **_kwargs: object())
    monkeypatch.setattr(runner, "_source_fingerprint", lambda: "a" * 64)
    monkeypatch.setattr(
        runner,
        "_git_metadata",
        lambda: {"commit": "test-commit", "working_tree_dirty": True},
    )

    selector_calls = []
    original_selector = runner.select_stratified_gold_claims

    def recording_selector(golds, *, sample_size, seed):
        selector_calls.append((sample_size, seed))
        return original_selector(golds, sample_size=sample_size, seed=seed)

    monkeypatch.setattr(
        runner, "select_stratified_gold_claims", recording_selector)

    checkpoint_reads = []
    provider_constructions = []
    manifest_calls = []

    def reject_manifest(path, config):
        manifest_calls.append((path, config))
        raise ValueError(
            "checkpoint configuration mismatch; refusing to resume")

    monkeypatch.setattr(runner, "ensure_checkpoint_manifest", reject_manifest)
    monkeypatch.setattr(
        runner,
        "read_existing_records",
        lambda path: checkpoint_reads.append(path) or {},
    )
    monkeypatch.setattr(
        runner,
        "GroqLLMProvider",
        lambda **kwargs: provider_constructions.append(kwargs),
    )

    with pytest.raises(ValueError, match="configuration mismatch"):
        runner.run_evaluation(args)

    assert len(manifest_calls) == 1
    assert manifest_calls[0][1]["provider"] == "groq"
    assert manifest_calls[0][1]["claims_sha256"]
    assert manifest_calls[0][1]["selection_strategy"] == "stratified"
    assert manifest_calls[0][1]["selection_seed"] == 73
    assert manifest_calls[0][1]["selected_claims"] == 1
    assert manifest_calls[0][1]["max_claims_limit"] == 1
    assert selector_calls == [(1, 73)]
    assert manifest_calls[0][1]["source_fingerprint_sha256"] == "a" * 64
    assert checkpoint_reads == []
    assert provider_constructions == []
    assert not summary_path.exists()


@pytest.mark.parametrize("interrupt_first", [False, True], ids=["failure", "interruption"])
def test_run_evaluation_resumes_completed_claims_and_retries_errors(tmp_path, monkeypatch, interrupt_first) -> None:
    from types import SimpleNamespace

    from scripts import run_scifact_rag_eval as runner

    claims_path = tmp_path / "claims.jsonl"
    claims = [
        {"id": 1, "claim": "Claim one", "evidence": {}},
        {"id": 2, "claim": "Claim two", "evidence": {}},
        {"id": 3, "claim": "Claim three", "evidence": {}},
    ]
    claims_path.write_text(
        "".join(json.dumps(row) + "\n" for row in claims),
        encoding="utf-8",
    )
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        json.dumps({
            "doc_id": 100,
            "title": "Fixture document",
            "abstract": ["A fixture sentence."],
            "structured": False,
        }) + "\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "experiment.jsonl"
    summary_path = tmp_path / "summary.json"
    args = runner.build_parser().parse_args([
        "--claims", str(claims_path),
        "--corpus", str(corpus_path),
        "--output", str(checkpoint),
        "--summary", str(summary_path),
        "--fail-fast",
    ])

    monkeypatch.setattr(runner, "load_groq_env", lambda _path: True)
    monkeypatch.setattr("hs.models.sentence_embedder",
                        lambda **_kwargs: object())

    class FakeCachedEmbedder:
        def __init__(self, *_args, **_kwargs):
            self.verified_embedding_identity = {
                "model_revision": "fixture-revision"}
            self.stats = {}

    class FakePipeline:
        def __init__(self, *_args, **_kwargs):
            self.last_timing_ms = {}
            self.chunks = []

        def search(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(runner, "CachedEmbedder", FakeCachedEmbedder)
    monkeypatch.setattr(runner, "HybridPipeline", FakePipeline)
    monkeypatch.setattr(runner, "_source_fingerprint", lambda: "a" * 64)
    monkeypatch.setattr(
        runner,
        "_git_metadata",
        lambda: {"commit": "fixture-commit", "working_tree_dirty": True},
    )

    provider_constructions = []
    engine_calls = []
    engine_instances = []

    class FakeProvider:
        def __init__(self, **kwargs):
            provider_constructions.append(dict(kwargs))

        def complete(self, _request):
            raise AssertionError("Fake engine must not call a live provider")

    class FakeEngine:
        def __init__(self, **_kwargs):
            self.run_number = len(engine_instances)
            engine_instances.append(self)

        def run(self, claim_text, *, mode, k):
            engine_calls.append((self.run_number, claim_text, mode, k))
            if self.run_number == 0 and claim_text == "Claim two":
                if interrupt_first:
                    raise KeyboardInterrupt("simulated process interruption")
                raise RuntimeError("simulated first-attempt failure")

            ev1 = SimpleNamespace(
                evidence_id="ev-1", rank=1, doc_id="10", chunk_id="10:0",
                title="Source one",
                metadata={"scifact_abstract_sentences": ["Shared passage."]},
            )
            ev_duplicate = SimpleNamespace(
                evidence_id="ev-duplicate", rank=2, doc_id="10", chunk_id="10:1",
                title="Source one",
                metadata={"scifact_abstract_sentences": ["Shared passage."]},
            )
            ev2 = SimpleNamespace(
                evidence_id="ev-2", rank=3, doc_id="20", chunk_id="20:0",
                title="Source two",
                metadata={"scifact_abstract_sentences": [
                    "Independent passage."]},
            )
            retrieved_evidence = SimpleNamespace(
                items=[ev1, ev_duplicate, ev2])
            ordered_evidence = SimpleNamespace(items=[ev1, ev2])
            selected_evidence = SimpleNamespace(items=[ev2])
            ordering_report = SimpleNamespace(
                input_evidence_ids=("ev-1", "ev-duplicate", "ev-2"),
                retained_evidence_ids=("ev-1", "ev-2"),
                deduplicated_evidence_ids=("ev-duplicate",),
                source_count=2,
            )
            response = SimpleNamespace(
                text='{"answer":"fixture"}',
                model="fixture-model",
                finish_reason="STOP",
                request_id="fixture-request",
                usage=None,
            )
            request = SimpleNamespace(messages=[])
            return SimpleNamespace(
                response=response,
                request=request,
                prediction={},
                retrieved_evidence=retrieved_evidence,
                ordered_evidence=ordered_evidence,
                ordering_report=ordering_report,
                selected_evidence=selected_evidence,
                budget_report=None,
                abstention_reason=None,
            )
    monkeypatch.setattr(runner, "GroqLLMProvider", FakeProvider)
    monkeypatch.setattr(runner, "SciFactRAGEngine", FakeEngine)

    summary_snapshots = []
    attempt_history_snapshots = []

    def fake_build_summary(golds, records, *, run_config, attempt_history=None):
        snapshot = [dict(record) for record in records]
        summary_snapshots.append(snapshot)
        attempt_history_snapshots.append(
            [dict(record) for record in (attempt_history or [])])
        completed = sum(record["status"] == "completed" for record in snapshot)
        return {
            "complete": completed == len(golds),
            "counts": {
                "completed_claims": completed,
                "total_claims": len(golds),
                "completion_rate": completed / len(golds),
            },
        }

    monkeypatch.setattr(runner, "build_summary", fake_build_summary)
    monkeypatch.setattr(runner, "_write_summary_atomic", lambda *_args: None)

    if interrupt_first:
        with pytest.raises(KeyboardInterrupt):
            runner.run_evaluation(args)
    else:
        first_summary = runner.run_evaluation(args)
        assert first_summary["complete"] is False
    first_records = runner.read_existing_records(checkpoint)
    first_events = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
    assert first_events[0]["status"] == "started"
    assert first_events[0]["attempt"] == 1
    assert first_events[2]["status"] == "started"
    assert first_events[2]["claim_id"] == 2
    raw_first_record = json.loads(
        checkpoint.read_text(encoding="utf-8").splitlines()[1])
    assert [item["evidence_id"] for item in raw_first_record["retrieved_evidence"]] == [
        "ev-1", "ev-duplicate", "ev-2"]
    assert [item["evidence_id"]
            for item in raw_first_record["ordered_evidence"]] == ["ev-1", "ev-2"]
    assert raw_first_record["ordering_report"]["source_count"] == 2
    assert first_records["1"]["status"] == "completed"
    assert first_records["1"]["attempt"] == 1
    assert [item["evidence_id"] for item in first_records["1"]
            ["retrieved_evidence"]] == ["ev-1", "ev-duplicate", "ev-2"]
    assert [item["evidence_id"] for item in first_records["1"]
            ["ordered_evidence"]] == ["ev-1", "ev-2"]
    assert [item["evidence_id"]
            for item in first_records["1"]["selected_evidence"]] == ["ev-2"]
    assert first_records["1"]["ordering_report"] == {"input_evidence_ids": [
        "ev-1", "ev-duplicate", "ev-2"], "retained_evidence_ids": ["ev-1", "ev-2"], "deduplicated_evidence_ids": ["ev-duplicate"], "source_count": 2}
    assert [row["evidence_id"] for row in first_records["1"]["retrieved_evidence"]] == [
        "ev-1", "ev-duplicate", "ev-2"
    ]
    assert [row["evidence_id"] for row in first_records["1"]["ordered_evidence"]] == [
        "ev-1", "ev-2"
    ]
    assert [row["evidence_id"]
            for row in first_records["1"]["selected_evidence"]] == ["ev-2"]
    assert first_records["1"]["ordering_report"] == {
        "input_evidence_ids": ["ev-1", "ev-duplicate", "ev-2"],
        "retained_evidence_ids": ["ev-1", "ev-2"],
        "deduplicated_evidence_ids": ["ev-duplicate"],
        "source_count": 2,
    }
    assert first_records["2"]["attempt"] == 1
    if interrupt_first:
        assert first_records["2"]["status"] == "started"
        partial = build_summary(claims, list(first_records.values()), run_config={"checkpoint_lifecycle": "attempt-events-v1"}, attempt_history=first_events)
        assert partial["counts"]["interrupted_claims"] == 1
        assert partial["counts"]["pending_claims"] == 1
        assert partial["errors"] == []
    else:
        assert first_records["2"]["status"] == "error"
        assert first_records["2"]["retrieved_evidence"] is None
        assert first_records["2"]["ordered_evidence"] is None
        assert first_records["2"]["ordering_report"] is None
        assert first_records["2"]["selected_evidence"] is None
    assert "3" not in first_records

    second_summary = runner.run_evaluation(args)
    assert second_summary["complete"] is True
    final_records = runner.read_existing_records(checkpoint)
    assert final_records["1"]["status"] == "completed"
    assert final_records["1"]["attempt"] == 1
    assert final_records["2"]["status"] == "completed"
    assert final_records["2"]["attempt"] == 2
    assert final_records["3"]["status"] == "completed"
    assert final_records["3"]["attempt"] == 1

    assert [claim for _, claim, _, _ in engine_calls] == [
        "Claim one", "Claim two", "Claim two", "Claim three"
    ]
    assert len(provider_constructions) == 2
    assert len(engine_instances) == 2
    if interrupt_first:
        assert len(summary_snapshots) == 1
        assert [len(history) for history in attempt_history_snapshots] == [7]
        history = runner.summarize_attempt_history(attempt_history_snapshots[0])
        assert history["total_attempts"] == 4
        assert history["claims_retried"] == 1
        assert history["error_attempts"] == 0
        assert history["final_error_claims"] == 0
    else:
        assert len(summary_snapshots) == 2
        assert [len(history) for history in attempt_history_snapshots] == [4, 8]
        assert runner.summarize_attempt_history(attempt_history_snapshots[0]) == {"total_attempts": 2, "claims_with_attempts": 2, "claims_retried": 0,
                                                                                  "retry_attempts": 0, "error_attempts": 1, "claims_recovered_after_error": 0, "recovered_error_attempts": 0, "final_error_claims": 1}
        assert runner.summarize_attempt_history(attempt_history_snapshots[1]) == {"total_attempts": 4, "claims_with_attempts": 3, "claims_retried": 1,
                                                                                  "retry_attempts": 1, "error_attempts": 1, "claims_recovered_after_error": 1, "recovered_error_attempts": 1, "final_error_claims": 0}


def test_build_summary_reports_strict_all_claims_accuracy():
    golds, records = _gold_and_records()

    golds.extend([
        {"id": 4, "claim": "Claim four", "evidence": {}},
        {"id": 5, "claim": "Claim five", "evidence": {}},
    ])

    records.append({
        "claim_id": 4,
        "status": "error",
        "error_type": "TimeoutError",
        "error": "simulated timeout",
    })

    summary = build_summary(golds, records, run_config={})
    strict = summary["metrics"]["strict_all_claims"]

    assert summary["metrics"]["evaluation_scope"] == "completed_claims_only"
    assert strict["scope"] == "all_claims"
    assert strict["total_claims"] == 5
    assert strict["completed_claims"] == 3
    assert strict["error_claims"] == 1
    assert strict["missing_claims"] == 1
    assert strict["correct_completed_claims"] == 3
    assert strict["incorrect_completed_claims"] == 0
    assert strict["strict_correct_claims"] == 3
    assert strict["strict_incorrect_claims"] == 2
    assert strict["accuracy"] == pytest.approx(0.6)
    assert summary["schema_version"] == 2
    assert summary["counts"]["failed_claims"] == 1
    assert summary["counts"]["incomplete_claims"] == 2
    assert summary["counts"]["unknown_outcome_claims"] == 1
    assert summary["counts"]["pending_claims"] == 0
    assert summary["unknown_outcome_claim_ids"] == [5]
    assert [row["claim_id"] for row in summary["errors"]] == [4]


@pytest.mark.parametrize(
    (
        "gold_evidence",
        "predicted_evidence",
        "expected_precision",
        "expected_recall",
        "expected_f1",
        "expected_abstention_rate",
    ),
    [
        pytest.param(
            {},
            {"10": {"label": "SUPPORT", "sentences": [0]}},
            None, 0.0, 0.0, 0.0,
            id="missed-gold-nei",
        ),
        pytest.param(
            {"10": [{"label": "SUPPORT", "sentences": [0]}]},
            {},
            0.0, None, 0.0, 1.0,
            id="false-abstention",
        ),
        pytest.param(
            {"10": [{"label": "SUPPORT", "sentences": [0]}]},
            {"10": {"label": "SUPPORT", "sentences": [0]}},
            None, None, None, 0.0,
            id="no-gold-nei-and-no-predicted-abstention",
        ),
        pytest.param(
            {},
            {},
            1.0, 1.0, 1.0, 1.0,
            id="correct-nei-abstention",
        ),
    ],
)
def test_abstention_metrics_have_explicit_undefined_denominators(
    gold_evidence,
    predicted_evidence,
    expected_precision,
    expected_recall,
    expected_f1,
    expected_abstention_rate,
):
    from scripts.run_scifact_rag_eval import _calculate_abstention_metrics

    metrics = _calculate_abstention_metrics(
        [{"evidence": gold_evidence}],
        [{"evidence": predicted_evidence}],
    )

    assert metrics["precision"] == expected_precision
    assert metrics["recall"] == expected_recall
    assert metrics["f1"] == expected_f1
    assert metrics["abstention_rate"] == expected_abstention_rate

def test_timed_provider_propagates_second_transient_rate_limit_after_exactly_one_retry(monkeypatch) -> None:
    from hs.llm import LLMRateLimitError
    from scripts.run_scifact_rag_eval import _TimedProvider

    class AlwaysLimitedProvider:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            raise LLMRateLimitError(
                "temporary rate limit",
                retryable=True,
                retry_after_seconds=2.0,
            )

    sleeps = []
    monkeypatch.setattr("scripts.run_scifact_rag_eval.time.sleep", sleeps.append)
    raw = AlwaysLimitedProvider()
    provider = _TimedProvider(raw)

    with pytest.raises(LLMRateLimitError, match="temporary rate limit"):
        provider.complete(object())

    assert raw.calls == 2
    assert sleeps == [2.0]
    assert provider.last_latency_seconds is not None


def test_timed_provider_preserves_last_request_and_response_for_error_telemetry() -> None:
    from hs.llm import LLMMessage, LLMRequest, LLMResponse, LLMUsage
    from scripts.run_scifact_rag_eval import _TimedProvider

    response = LLMResponse(
        text='{"evidence":',
        model="openai/gpt-oss-20b",
        finish_reason="length",
        usage=LLMUsage(prompt_tokens=120, completion_tokens=512, total_tokens=632),
        request_id="request-274",
    )

    class Provider:
        def complete(self, request):
            return response

    request = LLMRequest(
        messages=(LLMMessage(role="user", content="A test claim."),),
        max_output_tokens=512,
    )
    timed = _TimedProvider(Provider())

    assert timed.complete(request) is response
    assert timed.last_request is request
    assert timed.last_response is response

def test_run_evaluation_records_real_engine_truncation_telemetry_and_resets_between_claims(
    tmp_path, monkeypatch
) -> None:
    import json

    from hs.llm import LLMResponse, LLMUsage
    from scripts import run_scifact_rag_eval as runner

    claims_path = tmp_path / "claims.jsonl"
    claims = [
        {"id": 1, "claim": "Claim one", "evidence": {}},
        {"id": 2, "claim": "Claim two", "evidence": {}},
    ]
    claims_path.write_text(
        "".join(json.dumps(row) + "\n" for row in claims), encoding="utf-8"
    )
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        json.dumps(
            {
                "doc_id": 100,
                "title": "Fixture document",
                "abstract": ["A source sentence for the real RAG engine."],
                "structured": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "experiment.jsonl"
    summary_path = tmp_path / "summary.json"
    args = runner.build_parser().parse_args(
        [
            "--claims",
            str(claims_path),
            "--corpus",
            str(corpus_path),
            "--output",
            str(checkpoint),
            "--summary",
            str(summary_path),
        ]
    )

    monkeypatch.setattr(runner, "load_groq_env", lambda _path: True)
    monkeypatch.setattr("hs.models.sentence_embedder", lambda **_kwargs: object())

    class FakeCachedEmbedder:
        def __init__(self, *_args, **_kwargs):
            self.verified_embedding_identity = {
                "model_revision": "fixture-revision"
            }
            self.stats = {}

    class FakePipeline:
        def __init__(self, chunks, *_args, **_kwargs):
            self.chunks = list(chunks)
            self.last_timing_ms = {}
            assert len(self.chunks) == 1

        def search(self, query, *, mode, k):
            if query == "Claim two":
                raise RuntimeError("simulated retrieval failure")
            return [self.chunks[0].chunk_id]

    class FakeTokenCounter:
        def count_messages(self, _messages):
            return 1

    class FakeProvider:
        def __init__(self, **_kwargs):
            self.calls = 0

        def complete(self, _request):
            self.calls += 1
            return LLMResponse(
                text='{"evidence":{}}',
                model="fixture-model",
                finish_reason="length",
                usage=LLMUsage(
                    prompt_tokens=19, completion_tokens=7, total_tokens=26
                ),
                request_id="truncated-claim-one",
            )

    provider_instances = []

    def make_provider(**kwargs):
        provider = FakeProvider(**kwargs)
        provider_instances.append(provider)
        return provider

    monkeypatch.setattr(runner, "CachedEmbedder", FakeCachedEmbedder)
    monkeypatch.setattr(runner, "HybridPipeline", FakePipeline)
    monkeypatch.setattr(runner, "GPTOSSHarmonyTokenCounter", FakeTokenCounter)
    monkeypatch.setattr(runner, "GroqLLMProvider", make_provider)
    monkeypatch.setattr(runner, "_source_fingerprint", lambda: "a" * 64)
    monkeypatch.setattr(
        runner,
        "_git_metadata",
        lambda: {"commit": "fixture-commit", "working_tree_dirty": True},
    )

    def fake_build_summary(golds, records, *, run_config, attempt_history=None):
        return {
            "complete": False,
            "counts": {
                "completed_claims": sum(
                    record["status"] == "completed" for record in records
                ),
                "total_claims": len(golds),
                "completion_rate": 0.0,
            },
        }

    monkeypatch.setattr(runner, "build_summary", fake_build_summary)
    monkeypatch.setattr(runner, "_write_summary_atomic", lambda *_args: None)

    # Deliberately keep runner.SciFactRAGEngine, EvidenceContextBuilder,
    # EvidenceOrderer, TokenBudgetManager, and their tracking wrappers real.
    assert runner.SciFactRAGEngine.__module__ == "hs.scifact_rag"
    summary = runner.run_evaluation(args)

    assert summary["complete"] is False
    assert len(provider_instances) == 1
    assert provider_instances[0].calls == 1

    records = runner.read_existing_records(checkpoint)
    truncated = records["1"]
    retrieval_failure = records["2"]

    assert truncated["status"] == "error"
    assert truncated["error_type"] == "SciFactRAGResponseValidationError"
    assert "truncated" in truncated["error"].lower()
    assert truncated["response"] == {
        "text": '{"evidence":{}}',
        "model": "fixture-model",
        "finish_reason": "length",
        "request_id": "truncated-claim-one",
    }
    assert truncated["provider_usage"] == {
        "prompt_tokens": 19,
        "completion_tokens": 7,
        "total_tokens": 26,
    }
    assert truncated["provider_latency_seconds"] is not None
    assert truncated["prompt_sha256"]
    assert len(truncated["prompt_sha256"]) == 64
    assert truncated["retrieved_evidence"]
    assert truncated["ordered_evidence"]
    assert truncated["ordering_report"] is not None
    assert truncated["selected_evidence"]
    assert truncated["budget_report"] is not None

    assert retrieval_failure["status"] == "error"
    assert retrieval_failure["error_type"] == "RuntimeError"
    assert retrieval_failure["error"] == "simulated retrieval failure"
    assert retrieval_failure["retrieved_evidence"] is None
    assert retrieval_failure["ordered_evidence"] is None
    assert retrieval_failure["ordering_report"] is None
    assert retrieval_failure["selected_evidence"] is None
    assert retrieval_failure["budget_report"] is None
    assert retrieval_failure["response"] is None
    assert retrieval_failure["provider_usage"] is None
    assert retrieval_failure["provider_latency_seconds"] is None
    assert retrieval_failure["prompt_sha256"] is None


@pytest.mark.parametrize("lifecycle", [None, "attempt-events-v1"])
def test_checkpoint_summary_separates_absent_interrupted_and_failed_claims(lifecycle):
    golds = [{"id": i, "claim": f"Claim {i}", "evidence": {}} for i in (1, 2, 3)]
    records = [{"claim_id": 1, "attempt": 1, "status": "started"},
               {"claim_id": 2, "attempt": 1, "status": "error", "error_type": "TimeoutError"}]
    config = {"checkpoint_lifecycle": lifecycle} if lifecycle else {}
    summary = build_summary(golds, records, run_config=config)
    counts = summary["counts"]
    assert counts["completed_claims"] == 0
    assert counts["failed_claims"] == 1
    assert counts["interrupted_claims"] == 1
    assert counts["pending_claims"] == int(lifecycle is not None)
    assert counts["unknown_outcome_claims"] == int(lifecycle is None)
    assert counts["incomplete_claims"] == 3
    assert summary["interrupted_claim_ids"] == [1]
    assert summary["pending_claim_ids"] == ([3] if lifecycle else [])
    assert summary["unknown_outcome_claim_ids"] == ([] if lifecycle else [3])
    assert [row["claim_id"] for row in summary["errors"]] == [2]
    assert summary["metrics"]["strict_all_claims"]["accuracy"] == 0.0
    assert summary["complete"] is False


def test_checkpoint_reader_replays_started_terminal_and_interrupted_attempts(tmp_path):
    path = tmp_path / "events.jsonl"
    events = [
        {"claim_id": 1, "attempt": 1, "status": "started"},
        {"claim_id": 1, "attempt": 2, "status": "started"},
        {"claim_id": 1, "attempt": 2, "status": "completed"},
        {"claim_id": 2, "attempt": 1, "status": "started"},
    ]
    for event in events:
        append_jsonl_record(path, dict(event, schema_version=runner.RECORD_SCHEMA_VERSION))
    records = read_existing_records(path)
    assert records["1"]["status"] == "completed"
    assert records["1"]["attempt"] == 2
    assert records["2"]["status"] == "started"
    metrics = runner.summarize_attempt_history(events)
    assert metrics["total_attempts"] == 3
    assert metrics["claims_retried"] == 1
    assert metrics["error_attempts"] == 0


def test_new_checkpoint_requires_durable_started_events(tmp_path):
    path = tmp_path / "events.jsonl"
    append_jsonl_record(path, {"claim_id": 1, "attempt": 1, "status": "completed", "schema_version": runner.RECORD_SCHEMA_VERSION})
    assert read_existing_records(path)["1"]["status"] == "completed"
    with pytest.raises(ValueError, match="started event"):
        read_existing_records(path, require_started=True)


@pytest.mark.parametrize("events", [
    [(1, "started"), (1, "started")],
    [(1, "started"), (3, "started")],
    [(1, "started"), (2, "completed")],
    [(1, "started"), (1, "completed"), (2, "started")],
    [(1, "invalid-status")],
])
def test_checkpoint_reader_rejects_invalid_lifecycle_transitions(tmp_path, events):
    path = tmp_path / "events.jsonl"
    for attempt, status in events:
        append_jsonl_record(path, {"claim_id": 1, "attempt": attempt, "status": status, "schema_version": runner.RECORD_SCHEMA_VERSION})
    with pytest.raises(ValueError):
        read_existing_records(path)


def test_checkpoint_summary_rejects_inconsistent_event_history():
    golds = [{"id": 1, "claim": "Claim one", "evidence": {}}]
    with pytest.raises(ValueError, match="history"):
        build_summary(golds, [], run_config={"checkpoint_lifecycle": "attempt-events-v1"}, attempt_history=[{"claim_id": 1, "attempt": 1, "status": "started"}])


def test_timed_provider_paces_consecutive_requests(monkeypatch):
    now = [100.0]
    sends = []
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    class Provider:
        def complete(self, request):
            sends.append(now[0])
            now[0] += 3.0
            return "ok"

    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    provider = runner._TimedProvider(Provider(), min_request_interval_seconds=65.0)
    assert provider.complete(object()) == "ok"
    assert provider.complete(object()) == "ok"
    assert sends == [100.0, 168.0]
    assert sleeps == [65.0]


def test_timed_provider_paces_retry_without_double_counting_retry_after(monkeypatch):
    from hs.llm import LLMRateLimitError

    now = [100.0]
    sends = []
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    class Provider:
        def complete(self, request):
            sends.append(now[0])
            if len(sends) == 1:
                raise LLMRateLimitError("temporary limit", retryable=True, retry_after_seconds=2.0)
            return "ok"

    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    provider = runner._TimedProvider(Provider(), min_request_interval_seconds=65.0)
    assert provider.complete(object()) == "ok"
    assert sends == [100.0, 165.0]
    assert sleeps == [2.0, 63.0]


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
def test_timed_provider_rejects_invalid_pacing(value):
    with pytest.raises(ValueError, match="interval"):
        runner._TimedProvider(object(), min_request_interval_seconds=value)


def test_parser_exposes_request_pacing_and_rejects_invalid_interval_before_loading_env(monkeypatch):
    assert runner.build_parser().parse_args([]).min_request_interval_seconds == 0.0
    args = runner.build_parser().parse_args(["--min-request-interval-seconds", "65"])
    assert args.min_request_interval_seconds == 65.0
    args.min_request_interval_seconds = -1.0
    monkeypatch.setattr(runner, "load_groq_env", lambda *a: pytest.fail("must validate interval before loading env"))
    with pytest.raises(ValueError, match="interval"):
        runner.run_evaluation(args)


def test_runner_redacts_both_provider_keys_in_error_metadata(monkeypatch):
    from hs.llm import LLMProviderResponseError

    monkeypatch.setenv("GROQ_API_KEY", "groq-fixture-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fixture-secret")
    error = LLMProviderResponseError(
        "groq-fixture-secret gemini-fixture-secret",
        status_code=400,
        error_code="gemini-fixture-secret",
        provider_message="groq-fixture-secret gemini-fixture-secret",
    )
    assert runner._safe_error_message(error) == "[REDACTED] [REDACTED]"
    assert runner._serialize_llm_error(error) == {
        "provider_response_error": {
            "status_code": 400,
            "error_code": "[REDACTED]",
            "provider_message": "[REDACTED] [REDACTED]",
        }
    }
