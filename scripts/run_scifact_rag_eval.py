"""Run resumable SciFact RAG evaluation with optional Gemini failover.

The runner writes durable JSONL attempt-start and terminal events. Completed predictions are
scored with the official-compatible SciFact evaluator; failed provider or
validation calls remain explicit failures and are never converted to NEI.

Run from the repository root with:
    uv run python scripts/run_scifact_rag_eval.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Support direct script execution from the repository root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hs.cache import CachedEmbedder  # noqa: E402
from hs.context_builder import EvidenceContextBuilder  # noqa: E402
from hs.llm import (  # noqa: E402
    LLMProvider, LLMProviderResponseError, LLMProviderUnavailableError,
    LLMRateLimitError, LLMRequest, LLMResponse, LLMTimeoutError,
)
from hs.llm_groq import GroqLLMProvider  # noqa: E402
from hs.llm_gemini import GeminiLLMProvider  # noqa: E402
from hs.llm_failover import FailoverLLMProvider  # noqa: E402
from hs.llm_admission import GeminiRequestAdmission  # noqa: E402
from hs.llm_route_metrics import summarize_provider_routes  # noqa: E402
from hs.llm_configuration import load_provider_env, redact_provider_secrets  # noqa: E402
from hs.pipeline import HybridPipeline, MODES  # noqa: E402
from hs.scifact_evaluation import (  # noqa: E402
    _normalize_gold_evidence,
    SciFactEvaluator,
    evaluate_claim_verdicts,
    evaluate_citation_support,
)
from hs.scifact_rag import (  # noqa: E402
    SciFactCorpusLoader,
    SciFactPromptBuilder,
    SciFactRAGEngine,
    SciFactRAGResult,
)
from hs.token_budget import (  # noqa: E402
    GPTOSSHarmonyTokenCounter,
    TokenBudget,
    TokenBudgetManager,
)

DEFAULT_CLAIMS = Path(
    "data/raw/scifact_official/extracted/data/claims_dev.jsonl")
DEFAULT_CORPUS = Path("data/raw/scifact_official/extracted/data/corpus.jsonl")
DEFAULT_OUTPUT = Path("results/scifact_rag_dev_v2.jsonl")
DEFAULT_SUMMARY = Path("results/scifact_rag_dev_v2_summary.json")
DEFAULT_MODEL = "openai/gpt-oss-20b"
RECORD_SCHEMA_VERSION = 2
DEFAULT_EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_EMBEDDING_CACHE_DIR = Path(".cache/embeddings")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_groq_env(env_file: str | Path = ".env") -> bool:
    """Load Groq credentials without exposing the value."""
    return load_provider_env("GROQ_API_KEY", env_file)


def load_gemini_env(env_file: str | Path = ".env") -> bool:
    """Load Gemini credentials without exposing the value."""
    return load_provider_env("GEMINI_API_KEY", env_file)


def _claim_key(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("claim_id must be a non-empty string or integer")
    key = str(value)
    if not key.strip():
        raise ValueError("claim_id must be a non-empty string or integer")
    return key


def ensure_checkpoint_manifest(
    checkpoint: str | Path,
    run_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Create or validate the immutable configuration manifest for a JSONL checkpoint.

    A non-empty legacy checkpoint without a sidecar manifest is rejected rather
    than being silently assigned provenance it never recorded. The fingerprint
    detects accidental changes to the manifest and mismatched resume settings.
    """
    if not isinstance(run_config, Mapping):
        raise TypeError("run_config must be a mapping")

    checkpoint_path = Path(checkpoint)
    manifest_path = Path(str(checkpoint_path) + ".manifest.json")
    try:
        canonical_config = json.dumps(
            dict(run_config),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "run_config must contain only finite JSON-compatible values") from exc

    fingerprint = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()
    expected = {
        "schema_version": 1,
        "run_config": dict(run_config),
        "fingerprint_sha256": fingerprint,
    }

    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                "checkpoint manifest is unreadable or contains invalid JSON") from exc
        if not isinstance(existing, dict):
            raise ValueError("checkpoint manifest must be a JSON object")
        if existing.get("schema_version") != 1:
            raise ValueError(
                "checkpoint manifest has an unsupported schema version")
        stored_config = existing.get("run_config")
        stored_fingerprint = existing.get("fingerprint_sha256")
        if not isinstance(stored_config, dict) or not isinstance(stored_fingerprint, str):
            raise ValueError(
                "checkpoint manifest is missing configuration provenance")
        try:
            stored_canonical = json.dumps(
                stored_config,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "checkpoint manifest contains invalid configuration values") from exc
        actual_stored_fingerprint = hashlib.sha256(
            stored_canonical.encode("utf-8")
        ).hexdigest()
        if stored_fingerprint != actual_stored_fingerprint:
            raise ValueError(
                "checkpoint manifest fingerprint is corrupt or does not match its configuration")
        if stored_fingerprint != fingerprint:
            raise ValueError(
                "checkpoint configuration mismatch; refusing to resume")
        return existing

    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        raise ValueError(
            "non-empty legacy checkpoint has no manifest; refusing unsafe resume without provenance"
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = Path(str(manifest_path) + ".tmp")
    encoded = json.dumps(
        expected,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, manifest_path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return expected


def _fold_attempt_records(records: Sequence[Mapping[str, Any]], *, require_started: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Replay terminal-only legacy rows and durable start/terminal event pairs."""
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError("attempt history must be a sequence of mappings")
    history: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping) or "claim_id" not in record:
            raise ValueError("attempt history record must be a mapping with claim_id")
        key = _claim_key(record["claim_id"])
        attempt = record.get("attempt", 1)
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("attempt history contains an invalid attempt number")
        status = record.get("status")
        if status not in ("started", "completed", "error"):
            raise ValueError("attempt history contains an invalid status")
        if status == "started" and "attempt" not in record:
            raise ValueError("started event requires an explicit attempt number")
        attempts = history.setdefault(key, [])
        normalized = dict(record, attempt=attempt)
        if not attempts:
            if attempt != 1:
                raise ValueError("attempt history must start at attempt 1")
            if require_started and status != "started":
                raise ValueError("attempt history is missing a started event")
            attempts.append(normalized)
            continue
        if "attempt" not in record:
            raise ValueError(f"checkpoint contains duplicate claim_id {key!r} without attempt history")
        previous = attempts[-1]
        if previous["status"] == "completed":
            raise ValueError("attempt after completed claim is not allowed")
        if attempt == previous["attempt"] and previous["status"] == "started" and status in ("completed", "error"):
            attempts[-1] = normalized
            continue
        if attempt != previous["attempt"] + 1:
            raise ValueError("attempt history contains non-sequential or duplicate attempts")
        if (require_started or previous["status"] == "started") and status != "started":
            raise ValueError("new attempt after interruption requires a started event")
        attempts.append(normalized)
    return history


def summarize_attempt_history(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    history = _fold_attempt_records(records)
    total_attempts = sum(len(attempts) for attempts in history.values())
    error_attempts = sum(row["status"] == "error" for attempts in history.values() for row in attempts)

    recovered_claims = 0
    recovered_error_attempts = 0
    final_error_claims = 0

    for attempts in history.values():
        if attempts[-1]['status'] == 'error':
            final_error_claims += 1
        elif attempts[-1]['status'] == 'completed':
            prior_errors = sum(
                row['status'] == 'error' for row in attempts[:-1])
            if prior_errors:
                recovered_claims += 1
                recovered_error_attempts += prior_errors

    claim_count = len(history)
    return {
        'total_attempts': total_attempts,
        'claims_with_attempts': claim_count,
        'claims_retried': sum(len(attempts) > 1 for attempts in history.values()),
        'retry_attempts': total_attempts - claim_count,
        'error_attempts': error_attempts,
        'claims_recovered_after_error': recovered_claims,
        'recovered_error_attempts': recovered_error_attempts,
        'final_error_claims': final_error_claims,
    }


def read_existing_records(path: str | Path, *, require_started: bool = False) -> dict[str, dict[str, Any]]:
    """Return the latest validated attempt per claim from an append-only checkpoint.

    Legacy terminal-only rows remain readable. A started event without a terminal
    outcome represents an interrupted attempt when the checkpoint is reopened.
    """
    source = Path(path)
    if not source.exists():
        return {}

    events: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"checkpoint contains invalid JSON on line {line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"checkpoint line {line_number} must be a JSON object")
            if "claim_id" not in row:
                raise ValueError(
                    f"checkpoint line {line_number} is missing claim_id")
            if row.get("schema_version") != RECORD_SCHEMA_VERSION:
                raise ValueError(
                    f"checkpoint line {line_number} has unsupported record schema version"
                )

            events.append(row)
    history = _fold_attempt_records(events, require_started=require_started)
    return {key: attempts[-1] for key, attempts in history.items()}


def append_jsonl_record(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one JSON record and fsync it so a completed claim survives a crash."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    encoded = json.dumps(
        dict(record), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_gold_claims(golds: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(golds, (str, bytes)) or not isinstance(golds, Sequence):
        raise ValueError("golds must be a sequence of claim mappings")
    rows = list(golds)
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(
                f"gold claim at position {index} must be a mapping")
        if "id" not in row or "claim" not in row or "evidence" not in row:
            raise ValueError(
                f"gold claim at position {index} is missing required fields")
        key = _claim_key(row["id"])
        if key in seen:
            raise ValueError(f"duplicate gold claim ID {key!r}")
        if not isinstance(row["claim"], str) or not row["claim"].strip():
            raise ValueError(f"gold claim {key!r} has invalid claim text")
        if not isinstance(row["evidence"], Mapping):
            raise ValueError(f"gold claim {key!r} evidence must be a mapping")
        seen.add(key)
    if not rows:
        raise ValueError("gold claim set is empty")
    return rows


def select_stratified_gold_claims(
    golds: Sequence[Mapping[str, Any]],
    *,
    sample_size: int,
    seed: int,
) -> list[Mapping[str, Any]]:
    rows = _validate_gold_claims(golds)
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    if sample_size > len(rows):
        raise ValueError("sample_size cannot exceed the number of gold claims")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    labels = ("SUPPORT", "CONTRADICT", "NEI")
    groups: dict[str, list[Mapping[str, Any]]] = {
        label: [] for label in labels}
    for row in rows:
        evidence = _normalize_gold_evidence(row)
        verdicts = {item["label"] for item in evidence.values()}
        if len(verdicts) > 1:
            raise ValueError(
                f"gold claim {_claim_key(row['id'])!r} has conflicting verdict labels")
        verdict = next(iter(verdicts), "NEI")
        groups[verdict].append(row)

    available = [label for label in labels if groups[label]]
    if sample_size < len(available):
        raise ValueError(
            "sample_size must include at least one claim from each non-empty class")

    allocation = {label: (1 if groups[label] else 0) for label in labels}
    remaining = sample_size - len(available)
    if remaining:
        capacities = {label: len(
            groups[label]) - allocation[label] for label in available}
        total_capacity = sum(capacities.values())
        quotas = {label: remaining *
                  capacities[label] / total_capacity for label in available}
        for label in available:
            allocation[label] += math.floor(quotas[label])
        unassigned = sample_size - sum(allocation.values())
        priority = sorted(available, key=lambda label: (
            -(quotas[label] - math.floor(quotas[label])), labels.index(label)))
        for label in priority[:unassigned]:
            allocation[label] += 1

    selected_ids: set[str] = set()
    for label in available:
        ranked = sorted(
            groups[label],
            key=lambda row: hashlib.sha256(
                f"{seed}:{_claim_key(row['id'])}".encode("utf-8")
            ).digest(),
        )
        selected_ids.update(_claim_key(row["id"])
                            for row in ranked[:allocation[label]])

    return [row for row in rows if _claim_key(row["id"]) in selected_ids]


def _quantile_nearest_rank(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _validate_evidence_provenance(
    retrieved_evidence: object,
    ordered_evidence: object,
    ordering_report: object,
    selected_evidence: object,
    *,
    claim_id: object,
) -> None:
    """Validate the complete retrieved -> ordered -> selected evidence lineage."""
    def require_sequence(value: object, label: str):
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
            raise ValueError(
                f"completed record {claim_id!r} is missing {label} provenance"
            )
        return value

    def index_evidence(value: object, label: str):
        rows = require_sequence(value, label)
        indexed: dict[str, dict[str, Any]] = {}
        ids: list[str] = []
        for item in rows:
            if not isinstance(item, Mapping):
                raise ValueError(f"{label} entries must be mappings")
            evidence_id = item.get("evidence_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ValueError(f"{label} contains an invalid evidence ID")
            if evidence_id in indexed:
                raise ValueError(f"{label} contains a duplicate evidence ID")
            indexed[evidence_id] = dict(item)
            ids.append(evidence_id)
        return indexed, ids

    retrieved_by_id, retrieved_ids = index_evidence(
        retrieved_evidence, "retrieved evidence"
    )
    ordered_by_id, ordered_ids = index_evidence(
        ordered_evidence, "ordered evidence"
    )
    selected_by_id, selected_ids = index_evidence(
        selected_evidence, "selected evidence"
    )

    if not isinstance(ordering_report, Mapping):
        raise ValueError(
            f"completed record {claim_id!r} is missing ordering report provenance"
        )

    def report_ids(field: str) -> list[str]:
        values = ordering_report.get(field)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            raise ValueError(f"ordering report {field} must be a sequence")
        result = list(values)
        if any(not isinstance(value, str) or not value.strip() for value in result):
            raise ValueError(
                f"ordering report {field} must contain non-empty strings")
        if len(result) != len(set(result)):
            raise ValueError(
                f"ordering report {field} must contain unique IDs")
        return result

    input_ids = report_ids("input_evidence_ids")
    retained_ids = report_ids("retained_evidence_ids")
    deduplicated_ids = report_ids("deduplicated_evidence_ids")

    if input_ids != retrieved_ids:
        raise ValueError(
            "ordering report input evidence IDs do not match retrieved evidence")
    if retained_ids != ordered_ids:
        raise ValueError(
            "ordering report retained evidence IDs do not match ordered evidence")

    # Validate ordered payloads before report partitioning so unknown IDs are
    # reported as a lineage violation rather than a secondary partition error.
    for evidence_id, item in ordered_by_id.items():
        if evidence_id not in retrieved_by_id:
            raise ValueError(
                f"ordered evidence {evidence_id!r} is not present in retrieved evidence")
        if item != retrieved_by_id[evidence_id]:
            raise ValueError(
                f"ordered evidence {evidence_id!r} does not match retrieved evidence")

    retained_set = set(retained_ids)
    deduplicated_set = set(deduplicated_ids)
    input_set = set(input_ids)
    if retained_set & deduplicated_set or retained_set | deduplicated_set != input_set:
        raise ValueError(
            "ordering report retained and deduplicated IDs must partition input evidence IDs")
    expected_deduplicated = [
        evidence_id for evidence_id in input_ids if evidence_id not in retained_set]
    if deduplicated_ids != expected_deduplicated:
        raise ValueError(
            "ordering report deduplicated ID order does not match retrieved evidence")

    source_count = ordering_report.get("source_count")
    if (
        isinstance(source_count, bool)
        or not isinstance(source_count, int)
        or source_count < 0
        or source_count > len(ordered_ids)
    ):
        raise ValueError("ordering report source_count is invalid")

    source_keys = set()
    for item in ordered_by_id.values():
        source = item.get("source")
        if source is not None:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("ordered evidence contains an invalid source")
            source_keys.add(("source", source))
        else:
            doc_id = item.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(
                    "ordered evidence is missing a valid doc_id source fallback")
            source_keys.add(("doc_id", doc_id))
    if source_count != len(source_keys):
        raise ValueError(
            "ordering report source_count does not match ordered evidence")

    selected_positions: list[int] = []
    ordered_positions = {evidence_id: index for index,
                         evidence_id in enumerate(ordered_ids)}
    for evidence_id, item in selected_by_id.items():
        if evidence_id not in ordered_by_id:
            raise ValueError(
                f"selected evidence {evidence_id!r} is not present in ordered evidence")
        if item != ordered_by_id[evidence_id]:
            raise ValueError(
                f"selected evidence {evidence_id!r} does not match ordered evidence")
        selected_positions.append(ordered_positions[evidence_id])

    if selected_positions != sorted(selected_positions):
        raise ValueError(
            "selected evidence must preserve ordered evidence order")


def _validate_selected_evidence_is_retrieved(retrieved_evidence: object, selected_evidence: object, *, claim_id: object) -> None:
    if not isinstance(retrieved_evidence, Sequence) or isinstance(retrieved_evidence, (str, bytes, bytearray)):
        raise ValueError(
            f"completed record {claim_id!r} is missing retrieved evidence provenance")
    if not isinstance(selected_evidence, Sequence) or isinstance(selected_evidence, (str, bytes, bytearray)):
        raise ValueError(
            f"completed record {claim_id!r} is missing selected evidence provenance")
    retrieved_by_id = {}
    for item in retrieved_evidence:
        if not isinstance(item, Mapping):
            raise ValueError("retrieved evidence entries must be mappings")
        evidence_id = item.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip() or evidence_id in retrieved_by_id:
            raise ValueError(
                "retrieved evidence contains an invalid or duplicate evidence ID")
        retrieved_by_id[evidence_id] = dict(item)
    selected_ids = set()
    for item in selected_evidence:
        if not isinstance(item, Mapping):
            raise ValueError("selected evidence entries must be mappings")
        evidence_id = item.get("evidence_id")
        if not isinstance(evidence_id, str) or evidence_id not in retrieved_by_id:
            raise ValueError(
                f"selected evidence {evidence_id!r} is not present in retrieved evidence")
        if evidence_id in selected_ids:
            raise ValueError(
                "selected evidence contains a duplicate evidence ID")
        if dict(item) != retrieved_by_id[evidence_id]:
            raise ValueError(
                f"selected evidence {evidence_id!r} does not match retrieved evidence")
        selected_ids.add(evidence_id)


def _validate_selected_evidence_citations(prediction: Mapping[str, Any], selected_evidence: object, *, claim_id: object) -> None:
    if not isinstance(selected_evidence, Sequence) or isinstance(selected_evidence, (str, bytes, bytearray)):
        raise ValueError(
            f"completed record {claim_id!r} is missing selected evidence provenance")
    by_doc: dict[str, set[int]] = {}
    seen_evidence_ids: set[str] = set()
    for item in selected_evidence:
        if not isinstance(item, Mapping):
            raise ValueError("selected evidence entries must be mappings")
        evidence_id = item.get("evidence_id")
        doc_id = item.get("doc_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip() or evidence_id in seen_evidence_ids:
            raise ValueError(
                "selected evidence contains an invalid or duplicate evidence ID")
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in by_doc:
            raise ValueError(
                "selected evidence contains an invalid or duplicate document ID")
        sentence_rows = item.get("sentences")
        if not isinstance(sentence_rows, Sequence) or isinstance(sentence_rows, (str, bytes, bytearray)):
            raise ValueError("selected evidence sentences must be a sequence")
        indices: set[int] = set()
        for sentence in sentence_rows:
            if not isinstance(sentence, Mapping):
                raise ValueError(
                    "selected evidence sentence entries must be mappings")
            index = sentence.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in indices:
                raise ValueError(
                    "selected evidence contains an invalid or duplicate sentence index")
            if not isinstance(sentence.get("text"), str):
                raise ValueError(
                    "selected evidence sentence text must be a string")
            indices.add(index)
        seen_evidence_ids.add(evidence_id)
        by_doc[doc_id] = indices
    for doc_id, cited in prediction.items():
        if not isinstance(doc_id, str) or doc_id not in by_doc:
            raise ValueError(
                f"citation document {doc_id!r} is not present in selected evidence")
        if not isinstance(cited, Mapping):
            raise ValueError("citation prediction must be a mapping")
        sentence_indices = cited.get("sentences")
        if not isinstance(sentence_indices, Sequence) or isinstance(sentence_indices, (str, bytes, bytearray)):
            raise ValueError("citation sentence indices must be a sequence")
        for index in sentence_indices:
            if isinstance(index, bool) or not isinstance(index, int) or index not in by_doc[doc_id]:
                raise ValueError(
                    f"citation sentence {index!r} is not present in selected evidence for {doc_id!r}")


def _calculate_abstention_metrics(
    golds: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(golds) != len(predictions):
        raise ValueError("golds and predictions must have equal lengths")

    gold_nei_flags: list[bool] = []
    predicted_abstention_flags: list[bool] = []

    for index, (gold, prediction) in enumerate(zip(golds, predictions)):
        if not isinstance(gold, Mapping):
            raise ValueError(f"gold at position {index} must be a mapping")
        if not isinstance(prediction, Mapping):
            raise ValueError(
                f"prediction at position {index} must be a mapping"
            )

        gold_evidence = gold.get("evidence")
        predicted_evidence = prediction.get("evidence")

        if not isinstance(gold_evidence, Mapping):
            raise ValueError(
                f"gold evidence at position {index} must be a mapping")
        if not isinstance(predicted_evidence, Mapping):
            raise ValueError(
                f"predicted evidence at position {index} must be a mapping"
            )

        gold_nei_flags.append(not bool(gold_evidence))
        predicted_abstention_flags.append(not bool(predicted_evidence))

    gold_nei_count = sum(gold_nei_flags)
    predicted_abstention_count = sum(predicted_abstention_flags)

    correct_abstentions = sum(
        gold and predicted
        for gold, predicted in zip(
            gold_nei_flags, predicted_abstention_flags
        )
    )
    false_abstentions = sum(
        not gold and predicted
        for gold, predicted in zip(
            gold_nei_flags, predicted_abstention_flags
        )
    )
    missed_nei = sum(
        gold and not predicted
        for gold, predicted in zip(
            gold_nei_flags, predicted_abstention_flags
        )
    )

    precision = (
        correct_abstentions / predicted_abstention_count
        if predicted_abstention_count
        else None
    )
    recall = (
        correct_abstentions / gold_nei_count
        if gold_nei_count
        else None
    )

    f1_denominator = (
        2 * correct_abstentions + false_abstentions + missed_nei
    )
    f1 = (
        2 * correct_abstentions / f1_denominator
        if f1_denominator
        else None
    )

    total_claims = len(golds)

    return {
        "gold_nei_claims": gold_nei_count,
        "predicted_abstentions": predicted_abstention_count,
        "correct_abstentions": correct_abstentions,
        "false_abstentions": false_abstentions,
        "missed_nei": missed_nei,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "abstention_rate": (
            predicted_abstention_count / total_claims
            if total_claims
            else None
        ),
    }


def build_summary(
    golds: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    run_config: Mapping[str, Any],
    attempt_history: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build official and claim-verdict metrics from completed claims, plus
    strict all-claims accuracy in which failed and missing claims count as wrong."""
    gold_rows = _validate_gold_claims(golds)
    if not isinstance(run_config, Mapping):
        raise TypeError("run_config must be a mapping")

    attempt_history_metrics = (
        summarize_attempt_history(attempt_history)
        if attempt_history is not None
        else None
    )

    gold_by_id = {_claim_key(row["id"]): row for row in gold_rows}
    records_by_id: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record at position {index} must be a mapping")
        if "claim_id" not in record:
            raise ValueError(f"record at position {index} is missing claim_id")
        key = _claim_key(record["claim_id"])
        if key not in gold_by_id:
            raise ValueError(f"record has unknown claim_id {key!r}")
        if key in records_by_id:
            raise ValueError(f"duplicate record claim_id {key!r}")
        status = record.get("status")
        if status not in ("completed", "error", "started"):
            raise ValueError(f"record {key!r} has invalid status")
        records_by_id[key] = record

    event_lifecycle = run_config.get("checkpoint_lifecycle") == "attempt-events-v1"
    if event_lifecycle and attempt_history is not None:
        history = _fold_attempt_records(attempt_history, require_started=True)
        latest = {key: attempts[-1] for key, attempts in history.items()}
        expected = {key: dict(row, attempt=row.get("attempt", 1)) for key, row in records_by_id.items()}
        if latest != expected:
            raise ValueError("attempt history does not match latest checkpoint records")

    completed_records = [
        records_by_id[_claim_key(gold["id"])]
        for gold in gold_rows
        if _claim_key(gold["id"]) in records_by_id
        and records_by_id[_claim_key(gold["id"])].get("status") == "completed"
    ]
    completed_ids = {_claim_key(row["claim_id"]) for row in completed_records}
    completed_golds = [row for row in gold_rows if _claim_key(
        row["id"]) in completed_ids]
    predictions: list[dict[str, Any]] = []
    for record in completed_records:
        prediction = record.get("prediction")
        if not isinstance(prediction, Mapping):
            raise ValueError(
                f"completed record {_claim_key(record['claim_id'])!r} has no prediction mapping"
            )
        _validate_evidence_provenance(
            record.get("retrieved_evidence"),
            record.get("ordered_evidence"),
            record.get("ordering_report"),
            record.get("selected_evidence"),
            claim_id=record["claim_id"],
        )
        _validate_selected_evidence_citations(prediction, record.get(
            "selected_evidence"), claim_id=record["claim_id"])
        predictions.append(
            {"id": record["claim_id"], "evidence": dict(prediction)})

    total_claims = len(gold_rows)
    completed_count = len(completed_records)
    incomplete_count = total_claims - completed_count
    complete = completed_count == total_claims

    if completed_count:
        official_metrics: dict[str, Any] | None = SciFactEvaluator(verbose=True).evaluate(
            completed_golds, predictions
        )
        verdict_metrics: dict[str, Any] | None = evaluate_claim_verdicts(
            completed_golds, predictions
        )
        citation_support_metrics: dict[str, Any] | None = evaluate_citation_support(
            completed_golds, predictions
        )
    else:
        official_metrics = None
        verdict_metrics = None
        citation_support_metrics = None

    if completed_count:
        abstention_metrics = _calculate_abstention_metrics(
            completed_golds,
            predictions,
        )
    else:
        abstention_metrics = None

    confusion = (
        verdict_metrics["confusion_matrix"]
        if verdict_metrics is not None
        else {}
    )

    correct_completed_claims = sum(
        confusion.get(label, {}).get(label, 0)
        for label in ("SUPPORT", "CONTRADICT", "NEI")
    )

    incorrect_completed_claims = (
        completed_count - correct_completed_claims
    )

    error_claim_count = sum(
        record.get("status") == "error"
        for record in records_by_id.values()
    )

    absent_ids = [gold["id"] for gold in gold_rows if _claim_key(gold["id"]) not in records_by_id]
    interrupted_ids = [gold["id"] for gold in gold_rows if records_by_id.get(_claim_key(gold["id"]), {}).get("status") == "started"]
    pending_ids = absent_ids if event_lifecycle else []
    unknown_ids = [] if event_lifecycle else absent_ids
    missing_claim_count = len(absent_ids)

    strict_all_claims_metrics = {
        "scope": "all_claims",
        "total_claims": total_claims,
        "completed_claims": completed_count,
        "error_claims": error_claim_count,
        "missing_claims": missing_claim_count,
        "interrupted_claims": len(interrupted_ids),
        "pending_claims": len(pending_ids),
        "unknown_outcome_claims": len(unknown_ids),
        "correct_completed_claims": correct_completed_claims,
        "incorrect_completed_claims": incorrect_completed_claims,
        "strict_correct_claims": correct_completed_claims,
        "strict_incorrect_claims": (
            total_claims - correct_completed_claims
        ),
        "accuracy": (
            correct_completed_claims / total_claims
            if total_claims
            else None
        ),
    }

    usage_totals = {"prompt_tokens": 0,
                    "completion_tokens": 0, "total_tokens": 0}
    usage_reported_claims = 0
    for record in completed_records:
        usage = record.get("provider_usage")
        if not isinstance(usage, Mapping):
            continue
        reported_any = False
        for field in usage_totals:
            value = usage.get(field)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid provider usage field {field!r}")
            usage_totals[field] += value
            reported_any = True
        usage_reported_claims += int(reported_any)

    abstentions: dict[str, int] = {}
    latencies: list[float] = []
    provider_latencies: list[float] = []
    for record in completed_records:
        reason = record.get("abstention_reason")
        if reason is not None:
            if not isinstance(reason, str) or not reason:
                raise ValueError(
                    "abstention_reason must be a non-empty string or None")
            abstentions[reason] = abstentions.get(reason, 0) + 1
        elapsed = record.get("elapsed_seconds")
        if elapsed is not None:
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(float(elapsed)) or elapsed < 0:
                raise ValueError(
                    "elapsed_seconds must be non-negative or None")
            latencies.append(float(elapsed))
        provider_elapsed = record.get("provider_latency_seconds")
        if provider_elapsed is not None:
            if isinstance(provider_elapsed, bool) or not isinstance(provider_elapsed, (int, float)) or not math.isfinite(float(provider_elapsed)) or provider_elapsed < 0:
                raise ValueError(
                    "provider_latency_seconds must be non-negative or None")
            provider_latencies.append(float(provider_elapsed))

    route_metrics = summarize_provider_routes(
        list(records_by_id.values()), require_route=run_config.get("provider") == "groq+gemini"
    )
    for group in route_metrics["providers"].values():
        ids = {_claim_key(value) for value in group["completed_claim_ids"]}
        subset = [(gold, prediction) for gold, prediction in zip(completed_golds, predictions)
                  if _claim_key(gold["id"]) in ids]
        if subset:
            group_golds, group_predictions = map(list, zip(*subset))
            group["quality_metrics"] = {
                "scope": "attributed_validated_claims_only",
                "official": SciFactEvaluator(verbose=True).evaluate(group_golds, group_predictions),
                "claim_verdicts": evaluate_claim_verdicts(group_golds, group_predictions),
                "abstention": _calculate_abstention_metrics(group_golds, group_predictions),
                "citation_support": evaluate_citation_support(group_golds, group_predictions),
            }
        else:
            group["quality_metrics"] = None

    errors = []
    for gold in gold_rows:
        claim_key = _claim_key(gold["id"])
        record = records_by_id.get(claim_key)
        if record is not None and record.get("status") == "error":
            error_entry = {
                "claim_id": record["claim_id"],
                "error_type": record.get("error_type", "UnknownError"),
                "error": record.get("error", "evaluation failed"),
            }
            for metadata_key in ("provider_rate_limit", "provider_response_error"):
                metadata = record.get(metadata_key)
                if isinstance(metadata, Mapping):
                    error_entry[metadata_key] = dict(metadata)
            errors.append(error_entry)

    return {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": complete,
        "counts": {
            "total_claims": total_claims,
            "completed_claims": completed_count,
            "failed_claims": error_claim_count,
            "pending_claims": len(pending_ids),
            "interrupted_claims": len(interrupted_ids),
            "unknown_outcome_claims": len(unknown_ids),
            "incomplete_claims": incomplete_count,
            "completion_rate": completed_count / total_claims,
        },
        "attempt_history": attempt_history_metrics,
        "provider_route_metrics": route_metrics,
        "metrics": {
            "evaluation_scope": "all_claims" if complete else "completed_claims_only",
            "official": official_metrics,
            "claim_verdicts": verdict_metrics,
            "abstention": abstention_metrics,
            "citation_support": citation_support_metrics,
            "strict_all_claims": strict_all_claims_metrics,
        },
        "provider_usage": usage_totals,
        "provider_usage_reported_claims": usage_reported_claims,
        "abstentions": dict(sorted(abstentions.items())),
        "latency": {
            "completed_claims_with_latency": len(latencies),
            "mean_elapsed_seconds": statistics.fmean(latencies) if latencies else None,
            "median_elapsed_seconds": statistics.median(latencies) if latencies else None,
            "p95_elapsed_seconds": _quantile_nearest_rank(latencies, 0.95),
            "max_elapsed_seconds": max(latencies) if latencies else None,
            "mean_provider_seconds": statistics.fmean(provider_latencies) if provider_latencies else None,
        },
        "errors": errors,
        "pending_claim_ids": pending_ids,
        "interrupted_claim_ids": interrupted_ids,
        "unknown_outcome_claim_ids": unknown_ids,
        "run_config": dict(run_config),
    }


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {source} line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"{source} line {line_number} must be an object")
            rows.append(row)
    return rows


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    """Hash the runner and all first-party hs Python sources deterministically."""
    digest = hashlib.sha256()
    paths = [
        Path(__file__).resolve(),
        *sorted((_REPO_ROOT / "src" / "hs").rglob("*.py")),
    ]
    for path in paths:
        relative = path.relative_to(_REPO_ROOT).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _git_metadata() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "working_tree_dirty": bool(status) if status is not None else None,
    }


def _serialize_ordering_report(report: object) -> dict[str, Any]:
    """Serialize an evidence ordering report while preserving ID order."""
    id_fields = (
        "input_evidence_ids",
        "retained_evidence_ids",
        "deduplicated_evidence_ids",
    )
    serialized: dict[str, Any] = {}
    for name in id_fields:
        values = getattr(report, name, None)
        if not isinstance(values, tuple):
            raise ValueError(f"ordering report {name} must be a tuple")
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(
                f"ordering report {name} must contain non-empty strings")
        if len(set(values)) != len(values):
            raise ValueError(f"ordering report {name} must contain unique IDs")
        serialized[name] = list(values)

    source_count = getattr(report, "source_count", None)
    if (
        isinstance(source_count, bool)
        or not isinstance(source_count, int)
        or source_count < 0
    ):
        raise ValueError(
            "ordering report source_count must be a non-negative integer")

    input_ids = set(serialized["input_evidence_ids"])
    retained_ids = set(serialized["retained_evidence_ids"])
    deduplicated_ids = set(serialized["deduplicated_evidence_ids"])
    if retained_ids & deduplicated_ids or retained_ids | deduplicated_ids != input_ids:
        raise ValueError(
            "ordering report retained and deduplicated IDs must partition input IDs")
    if source_count > len(retained_ids):
        raise ValueError(
            "ordering report source_count cannot exceed retained evidence count")

    serialized["source_count"] = source_count
    return serialized


def _serialize_evidence(collection) -> list[dict[str, Any]]:
    rows = []
    for item in collection.items:
        metadata = item.metadata
        sentences = metadata.get("scifact_abstract_sentences", [])
        rows.append({
            "evidence_id": item.evidence_id,
            "rank": item.rank,
            "doc_id": item.doc_id,
            "chunk_id": item.chunk_id,
            "source": getattr(item, "source", None),
            "title": item.title,
            "sentences": [
                {"index": index, "text": sentence}
                for index, sentence in enumerate(sentences)
            ],
        })
    return rows


def _serialize_budget_report(report) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "included_evidence_ids": list(report.included_evidence_ids),
        "excluded_evidence_ids": list(report.excluded_evidence_ids),
        "estimated_prompt_tokens": report.estimated_prompt_tokens,
        "total_reserved_tokens": report.total_reserved_tokens,
        "remaining_context_tokens": report.remaining_context_tokens,
    }


class _TrackingContextBuilder:
    # Capture retrieval evidence for error records without changing engine behavior.
    def __init__(self, delegate) -> None:
        self._delegate = delegate
        self.last_evidence = None

    def reset(self) -> None:
        self.last_evidence = None

    def build(self, *args, **kwargs):
        self.last_evidence = self._delegate.build(*args, **kwargs)
        return self.last_evidence


class _TrackingEvidenceOrderer:
    # Capture the exact ordered evidence and report produced by the engine.
    def __init__(self, delegate) -> None:
        self._delegate = delegate
        self.last_evidence = None
        self.last_report = None

    def reset(self) -> None:
        self.last_evidence = None
        self.last_report = None

    def order(self, evidence):
        result = self._delegate.order(evidence)
        self.last_evidence = result.evidence
        self.last_report = result.report
        return result


class _TrackingTokenBudgetManager:
    # Capture the completed budget result while preserving delegate behavior.
    def __init__(self, delegate) -> None:
        self._delegate = delegate
        self.last_result = None

    def reset(self) -> None:
        self.last_result = None

    def fit(self, *args, **kwargs):
        self.last_result = None
        result = self._delegate.fit(*args, **kwargs)
        self.last_result = result
        return result


class _TimedProvider:
    """Bounded per-provider operation retries, pacing and request/response trace.

    A generation timeout may have been processed remotely; repeated calls can
    consume quota or billing. Never retry output-validation or programming errors.
    Operation attempts are adapter invocations, not verified HTTP sends.
    """

    MAX_RATE_LIMIT_RETRIES = 1
    MAX_TRANSPORT_RETRIES = 2
    MAX_RETRY_DELAY_SECONDS = 60.0
    TRANSPORT_BACKOFF_BASE_SECONDS = 2.0
    TRANSPORT_BACKOFF_CAP_SECONDS = 8.0
    TRANSPORT_JITTER_SECONDS = 1.0

    def __init__(self, provider: LLMProvider, *, min_request_interval_seconds: float = 0.0,
                 provider_name: str | None = None) -> None:
        if (isinstance(min_request_interval_seconds, bool)
                or not isinstance(min_request_interval_seconds, (int, float))
                or not math.isfinite(min_request_interval_seconds)
                or min_request_interval_seconds < 0):
            raise ValueError("minimum request interval must be finite and non-negative")
        self._provider = provider
        self._provider_name = provider_name
        self._min_request_interval_seconds = float(min_request_interval_seconds)
        self._last_send_finished: float | None = None
        self.last_latency_seconds: float | None = None
        self.last_request: LLMRequest | None = None
        self.last_response: LLMResponse | None = None
        self._operation_attempts: list[dict[str, Any]] = []

    def reset_claim(self) -> None:
        self.last_latency_seconds = None
        self.last_request = None
        self.last_response = None
        self._operation_attempts.clear()

    def operation_metadata(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._operation_attempts]

    def _call_with_policy(self, call, request, *, operation: str):
        """Share pacing and a finite retry budget across each operation's attempts."""
        rate_retries = transport_retries = 0
        max_retries = max(self.MAX_RATE_LIMIT_RETRIES, self.MAX_TRANSPORT_RETRIES)
        for attempt in range(max_retries + 1):
            pacing_wait = 0.0
            if self._last_send_finished is not None and self._min_request_interval_seconds:
                remaining = self._min_request_interval_seconds - (time.monotonic() - self._last_send_finished)
                if remaining > 0:
                    time.sleep(remaining)
                    pacing_wait = remaining
            started = time.monotonic()
            trace = {
                "provider": self._provider_name,
                "operation": operation,
                "attempt": attempt + 1,
                "status": "interrupted",
                "error_type": None,
                "status_code": None,
                "pacing_wait_seconds": pacing_wait,
                "retry_wait_seconds": 0.0,
            }
            delay = None
            try:
                result = call(request)
                trace["status"] = "returned"
                return result
            except Exception as exc:
                # Observe unexpected exceptions, but never retry or convert them.
                trace["status"] = "error"
                trace["error_type"] = type(exc).__name__
                status_code = getattr(exc, "status_code", None)
                if isinstance(status_code, int) and not isinstance(status_code, bool):
                    trace["status_code"] = status_code
                if attempt >= max_retries:
                    raise
                if isinstance(exc, LLMRateLimitError):
                    candidate = exc.retry_after_seconds
                    if (rate_retries >= self.MAX_RATE_LIMIT_RETRIES or not exc.retryable
                            or candidate is None or not math.isfinite(candidate)
                            or not 0 <= candidate <= self.MAX_RETRY_DELAY_SECONDS):
                        raise
                    rate_retries += 1
                    delay = float(candidate)
                elif isinstance(exc, (LLMProviderUnavailableError, LLMTimeoutError)):
                    if transport_retries >= self.MAX_TRANSPORT_RETRIES:
                        raise
                    delay = min(self.TRANSPORT_BACKOFF_CAP_SECONDS,
                                self.TRANSPORT_BACKOFF_BASE_SECONDS * (2 ** transport_retries)
                                + random.uniform(0.0, self.TRANSPORT_JITTER_SECONDS))
                    transport_retries += 1
                else:
                    raise
                trace["retry_wait_seconds"] = delay
            finally:
                self._last_send_finished = time.monotonic()
                trace["adapter_elapsed_seconds"] = self._last_send_finished - started
                self._operation_attempts.append(trace)
            if delay is not None:
                time.sleep(delay)
        raise AssertionError("retry budget exhausted without returning or raising")

    def count_input_tokens(self, request):
        return self._call_with_policy(self._provider.count_input_tokens, request,
                                      operation="count_input_tokens")

    def complete(self, request):
        started = time.perf_counter()
        self.last_request = request
        self.last_response = None
        try:
            response = self._call_with_policy(self._provider.complete, request, operation="complete")
            if isinstance(response, LLMResponse):
                self.last_response = response
            return response
        finally:
            self.last_latency_seconds = time.perf_counter() - started


class _RoutedProvider(_TimedProvider):
    """Observe a complete route without retrying the whole router."""

    MAX_RATE_LIMIT_RETRIES = 0
    MAX_TRANSPORT_RETRIES = 0

    def __init__(self, provider: LLMProvider, *, primary: _TimedProvider, secondary: _TimedProvider) -> None:
        super().__init__(provider)
        self._primary_timed = primary
        self._secondary_timed = secondary

    def reset_claim(self) -> None:
        super().reset_claim()
        self._primary_timed.reset_claim()
        self._secondary_timed.reset_claim()
        self._provider.reset_trace()

    def operation_metadata(self) -> list[dict[str, Any]]:
        return self._primary_timed.operation_metadata() + self._secondary_timed.operation_metadata()

    def route_metadata(self) -> dict[str, Any]:
        router = self._provider
        attempts = [asdict(item) for item in router.last_attempts]
        return {
            "primary_provider": "groq",
            "actual_provider": router.last_provider,
            "fallback_used": any(item["provider"] == "gemini" and item["status"] in ("completed", "error") for item in attempts),
            "fallback_reason": router.last_fallback_reason,
            "provider_attempts": attempts,
        }


def _fallback_configuration(args: argparse.Namespace) -> dict[str, Any] | None:
    """Validate opt-in fallback settings before credentials or provider construction."""
    if args.fallback_model is None:
        if args.gemini_input_token_limit is not None or args.gemini_output_token_limit is not None:
            raise ValueError("Gemini token limits require --fallback-model")
        return None
    if not isinstance(args.fallback_model, str) or not args.fallback_model.strip():
        raise ValueError("fallback model must be non-empty")
    if args.gemini_input_token_limit is None or args.gemini_output_token_limit is None:
        raise ValueError("fallback requires explicit Gemini input and output token limits")
    # Validate the admission configuration without performing a token-count call.
    GeminiRequestAdmission(lambda request: 0, input_token_limit=args.gemini_input_token_limit,
                           output_token_limit=args.gemini_output_token_limit,
                           safety_margin_tokens=args.gemini_safety_margin_tokens)
    if args.max_output_tokens > args.gemini_output_token_limit:
        raise ValueError("request output budget exceeds Gemini output limit")
    for name, value, positive in (("Gemini request interval", args.gemini_min_request_interval_seconds, False),
                                  ("fallback cooldown", args.fallback_cooldown_seconds, True)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or (positive and value == 0)):
            raise ValueError(f"invalid {name}")
    if Path(args.output).resolve() == DEFAULT_OUTPUT.resolve() or Path(args.summary).resolve() == DEFAULT_SUMMARY.resolve():
        raise ValueError("fallback requires separate explicit output and summary paths")
    return {
        "policy": "groq-gemini-failover-v1",
        "model": args.fallback_model.strip(),
        "input_token_limit": args.gemini_input_token_limit,
        "output_token_limit": args.gemini_output_token_limit,
        "safety_margin_tokens": args.gemini_safety_margin_tokens,
        "min_request_interval_seconds": args.gemini_min_request_interval_seconds,
        "cooldown_seconds": args.fallback_cooldown_seconds,
        "token_counter": "Gemini SDK count_tokens (estimated system framing)",
    }


def _build_evaluation_provider(args: argparse.Namespace, fallback: dict[str, Any] | None):
    primary = _TimedProvider(GroqLLMProvider(model=args.model, timeout=args.timeout, max_retries=0),
                             min_request_interval_seconds=args.min_request_interval_seconds, provider_name="groq")
    if fallback is None:
        return primary
    secondary = _TimedProvider(GeminiLLMProvider(model=fallback["model"], timeout=args.timeout),
                               min_request_interval_seconds=fallback["min_request_interval_seconds"], provider_name="gemini")
    admission = GeminiRequestAdmission(secondary.count_input_tokens,
        input_token_limit=fallback["input_token_limit"], output_token_limit=fallback["output_token_limit"],
        safety_margin_tokens=fallback["safety_margin_tokens"])
    return _RoutedProvider(FailoverLLMProvider(primary, secondary, admit_fallback=admission,
                                               cooldown_seconds=fallback["cooldown_seconds"]),
                           primary=primary, secondary=secondary)


def _safe_error_message(exc: Exception) -> str:
    return redact_provider_secrets(str(exc))[:1500]


def _serialize_llm_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, LLMRateLimitError):
        return {
            "provider_rate_limit": {
                "retryable": exc.retryable,
                "retry_after_seconds": exc.retry_after_seconds,
                "error_code": redact_provider_secrets(exc.error_code) if exc.error_code else None,
                "provider_message": _safe_error_message(RuntimeError(exc.provider_message)) if exc.provider_message else None,
                "status_code": exc.status_code,
            }
        }
    if isinstance(exc, LLMProviderResponseError):
        metadata = {
            "status_code": exc.status_code,
            "error_code": redact_provider_secrets(exc.error_code) if exc.error_code else None,
            "provider_message": _safe_error_message(RuntimeError(exc.provider_message)) if exc.provider_message else None,
        }
        if any(value is not None for value in metadata.values()):
            return {"provider_response_error": metadata}
    return {}


def _write_summary_atomic(path: str | Path, summary: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(summary), ensure_ascii=False,
                   indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    temporary.replace(destination)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run resumable SciFact grounded-RAG evaluation.")
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-profile", choices=SciFactPromptBuilder.PROFILES,
                        default="legacy-v1", help="Opt in to a versioned SciFact prompt experiment")
    parser.add_argument("--fallback-model", default=None, help="Opt in to Gemini fallback; explicit model ID")
    parser.add_argument("--gemini-input-token-limit", type=int, default=None)
    parser.add_argument("--gemini-output-token-limit", type=int, default=None)
    parser.add_argument("--gemini-safety-margin-tokens", type=int, default=512)
    parser.add_argument("--gemini-min-request-interval-seconds", type=float, default=65.0,
                        help="Minimum delay after each Gemini count or generation attempt")
    parser.add_argument("--fallback-cooldown-seconds", type=float, default=300.0)
    parser.add_argument("--embedding-revision",
                        default=DEFAULT_EMBEDDING_REVISION)
    parser.add_argument("--embedding-cache-dir", type=Path,
                        default=DEFAULT_EMBEDDING_CACHE_DIR)
    parser.add_argument("--mode", choices=("bm25", "dense",
                        "hybrid"), default="hybrid")
    parser.add_argument("--k", type=int, default=10,
                        help="Retrieved documents per claim")
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--context-window-tokens", type=int, default=32768)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--safety-margin-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--min-request-interval-seconds", type=float, default=0.0,
                        help="Minimum delay after each provider attempt, including retries")
    parser.add_argument("--max-claims", type=int,
                        default=None, help="Optional smoke-test limit")
    parser.add_argument("--selection-strategy",
                        choices=("first", "stratified"), default="first")
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--no-bge-prefix", action="store_true")
    parser.add_argument("--no-resume", action="store_true",
                        help="Refuse an existing output file")
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.k < 1 or args.candidate_k < 1:
        raise ValueError("k and candidate_k must be positive")
    if args.max_claims is not None and args.max_claims < 1:
        raise ValueError("max_claims must be positive")
    selection_strategy = args.selection_strategy
    selection_seed = args.selection_seed
    if selection_strategy == "stratified" and args.max_claims is None:
        raise ValueError("stratified selection requires --max-claims")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if (isinstance(args.min_request_interval_seconds, bool)
            or not isinstance(args.min_request_interval_seconds, (int, float))
            or not math.isfinite(args.min_request_interval_seconds)
            or args.min_request_interval_seconds < 0):
        raise ValueError("minimum request interval must be finite and non-negative")

    prompt_builder = SciFactPromptBuilder(profile=args.prompt_profile)
    if args.prompt_profile != "legacy-v1" and (
        Path(args.output).resolve() == DEFAULT_OUTPUT.resolve()
        or Path(args.summary).resolve() == DEFAULT_SUMMARY.resolve()
    ):
        raise ValueError("experimental prompt requires explicit output and summary paths")
    fallback = _fallback_configuration(args)
    if not load_groq_env(args.env_file):
        raise RuntimeError(
            "GROQ_API_KEY is missing; set it in the process environment or configured env file"
        )

    if fallback is not None and not load_gemini_env(args.env_file):
        raise RuntimeError("GEMINI_API_KEY is missing for configured fallback")

    all_golds = _validate_gold_claims(_read_jsonl(args.claims))
    available_claim_count = len(all_golds)
    golds = all_golds
    if args.max_claims is not None:
        if selection_strategy == "stratified":
            golds = select_stratified_gold_claims(
                all_golds, sample_size=args.max_claims, seed=selection_seed)
        else:
            golds = all_golds[:args.max_claims]
    gold_ids = {_claim_key(row["id"]) for row in golds}

    output_path = Path(args.output)
    summary_path = Path(args.summary)
    protected_inputs = {Path(args.claims).resolve(),
                        Path(args.corpus).resolve()}
    if output_path.resolve() in protected_inputs or summary_path.resolve() in protected_inputs:
        raise ValueError(
            "output and summary paths must not overwrite benchmark inputs")
    if output_path.resolve() == summary_path.resolve():
        raise ValueError("output and summary paths must be different")
    if args.no_resume and output_path.exists():
        raise FileExistsError(
            f"output already exists; refusing to overwrite: {output_path}")
    # Build the real retrieval pipeline from the original sentence-preserving corpus.
    chunks = SciFactCorpusLoader().load(args.corpus)
    from hs.models import sentence_embedder

    raw_embedder = sentence_embedder(revision=args.embedding_revision)
    embed = CachedEmbedder(
        raw_embedder,
        args.embedding_cache_dir,
        model_id="BAAI/bge-small-en-v1.5",
        model_revision=args.embedding_revision,
        embedding_config=getattr(raw_embedder, "embedding_config", None),
    )
    embedding_identity = embed.verified_embedding_identity
    if embedding_identity is None:
        raise RuntimeError(
            "Embedding model revision/configuration could not be verified; refusing to use a persistent cache."
        )

    query_prefix = "" if args.no_bge_prefix else BGE_QUERY_PREFIX
    pipeline = HybridPipeline(
        chunks,
        embed,
        candidate_k=args.candidate_k,
        query_prefix=query_prefix,
    )

    run_config = {
        "provider": "groq" if fallback is None else "groq+gemini",
        "fallback": fallback,
        "checkpoint_lifecycle": "attempt-events-v1",
        "prompt_profile": args.prompt_profile,
        "model": args.model,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_revision_requested": args.embedding_revision,
        "embedding_revision_resolved": embedding_identity["model_revision"],
        "embedding_cache_dir": str(args.embedding_cache_dir),
        "embedding_identity_verified": True,
        "retrieval_mode": args.mode,
        "retrieval_k": args.k,
        "candidate_k": args.candidate_k,
        "query_prefix_enabled": bool(query_prefix),
        "token_counter": "GPTOSSHarmonyTokenCounter",
        "context_window_tokens": args.context_window_tokens,
        "max_output_tokens": args.max_output_tokens,
        "safety_margin_tokens": args.safety_margin_tokens,
        "provider_timeout_seconds": args.timeout,
        "provider_min_request_interval_seconds": args.min_request_interval_seconds,
        "provider_retry_policy": {
            "version": "bounded-transport-v1",
            "max_rate_limit_retries": _TimedProvider.MAX_RATE_LIMIT_RETRIES,
            "max_transport_retries": _TimedProvider.MAX_TRANSPORT_RETRIES,
            "max_total_retries_per_operation": max(_TimedProvider.MAX_RATE_LIMIT_RETRIES, _TimedProvider.MAX_TRANSPORT_RETRIES),
            "max_rate_limit_delay_seconds": _TimedProvider.MAX_RETRY_DELAY_SECONDS,
            "transport_backoff_base_seconds": _TimedProvider.TRANSPORT_BACKOFF_BASE_SECONDS,
            "transport_backoff_cap_seconds": _TimedProvider.TRANSPORT_BACKOFF_CAP_SECONDS,
            "transport_jitter_seconds": _TimedProvider.TRANSPORT_JITTER_SECONDS,
            "stop_after_exhausted_provider_failure": True,
        },
        "claims_path": str(args.claims),
        "corpus_path": str(args.corpus),
        "claims_sha256": _sha256_file(args.claims),
        "corpus_sha256": _sha256_file(args.corpus),
        "available_claims": available_claim_count,
        "selected_claims": len(golds),
        "max_claims_limit": args.max_claims,
        "selection_strategy": selection_strategy,
        "selection_seed": selection_seed,
        "python_version": sys.version,
        "pyproject_sha256": _sha256_file(_REPO_ROOT / "pyproject.toml"),
        "uv_lock_sha256": (
            _sha256_file(_REPO_ROOT / "uv.lock")
            if (_REPO_ROOT / "uv.lock").is_file()
            else None
        ),
        "source_fingerprint_sha256": _source_fingerprint(),
        "git": _git_metadata(),
    }

    manifest = ensure_checkpoint_manifest(output_path, run_config)
    run_config["experiment_fingerprint_sha256"] = manifest["fingerprint_sha256"]

    # Read and validate checkpoint records only after experiment identity matches.
    existing = read_existing_records(output_path, require_started=True)
    unknown_existing = set(existing) - gold_ids
    if unknown_existing:
        raise ValueError(
            "checkpoint contains claim IDs outside this selected dataset slice: "
            + ", ".join(sorted(unknown_existing)[:10])
        )

    provider = _build_evaluation_provider(args, fallback)
    token_counter = GPTOSSHarmonyTokenCounter()
    budget = TokenBudget(
        context_window_tokens=args.context_window_tokens,
        max_output_tokens=args.max_output_tokens,
        safety_margin_tokens=args.safety_margin_tokens,
    )
    context_tracker = _TrackingContextBuilder(EvidenceContextBuilder(pipeline))
    budget_tracker = _TrackingTokenBudgetManager(TokenBudgetManager(token_counter))
    engine = SciFactRAGEngine(
        provider=provider,
        context_builder=context_tracker,
        prompt_builder=prompt_builder,
        token_budget_manager=budget_tracker,
        token_budget=budget,
    )
    ordering_tracker = _TrackingEvidenceOrderer(getattr(engine, "_evidence_orderer", None))
    engine._evidence_orderer = ordering_tracker

    processed = len(existing)
    total = len(golds)
    for position, claim in enumerate(golds, start=1):
        claim_id = claim["id"]
        key = _claim_key(claim_id)
        previous = existing.get(key)
        if previous is not None and previous.get("status") == "completed":
            continue
        attempt = int(previous.get("attempt", 1)) + 1 if previous else 1

        start_record = {
            "schema_version": RECORD_SCHEMA_VERSION,
            "claim_id": claim_id,
            "attempt": attempt,
            "claim": claim["claim"],
            "status": "started",
        }
        append_jsonl_record(output_path, start_record)
        existing[key] = start_record
        started = time.perf_counter()
        provider.reset_claim()
        context_tracker.reset()
        ordering_tracker.reset()
        budget_tracker.reset()
        try:
            result: SciFactRAGResult = engine.run(
                claim["claim"], mode=args.mode, k=args.k
            )
            response = result.response
            usage = response.usage if response is not None else None
            request_text = "\n".join(
                f"{message.role}:{message.content}" for message in result.request.messages
            ) if result.request is not None else ""
            record = {
                "schema_version": RECORD_SCHEMA_VERSION,
                "claim_id": claim_id,
                "attempt": attempt,
                "claim": claim["claim"],
                "status": "completed",
                "prediction": result.prediction,
                "retrieved_evidence": _serialize_evidence(result.retrieved_evidence),
                "ordered_evidence": _serialize_evidence(result.ordered_evidence),
                "ordering_report": _serialize_ordering_report(result.ordering_report),
                "selected_evidence": _serialize_evidence(result.selected_evidence),
                "budget_report": _serialize_budget_report(result.budget_report),
                "abstention_reason": result.abstention_reason.value if result.abstention_reason else None,
                "response": {
                    "text": response.text,
                    "model": response.model,
                    "finish_reason": response.finish_reason,
                    "request_id": response.request_id,
                } if response is not None else None,
                "provider_usage": {
                    "prompt_tokens": usage.prompt_tokens if usage else None,
                    "completion_tokens": usage.completion_tokens if usage else None,
                    "total_tokens": usage.total_tokens if usage else None,
                } if usage is not None else None,
                "provider_latency_seconds": provider.last_latency_seconds,
                "elapsed_seconds": time.perf_counter() - started,
                "retrieval_timings_ms": dict(pipeline.last_timing_ms),
                "prompt_sha256": hashlib.sha256(request_text.encode("utf-8")).hexdigest() if request_text else None,
            }
        except Exception as exc:
            partial_response = provider.last_response
            partial_usage = partial_response.usage if partial_response is not None else None
            partial_request = provider.last_request
            partial_request_text = "\n".join(
                f"{message.role}:{message.content}" for message in partial_request.messages
            ) if partial_request is not None else ""
            partial_budget_result = budget_tracker.last_result
            partial_selected_evidence = (
                getattr(partial_budget_result, "evidence", None)
                if partial_budget_result is not None else None
            )
            if partial_selected_evidence is None and partial_budget_result is not None:
                partial_selected_evidence = getattr(
                    partial_budget_result, "selected_evidence", None
                )
            partial_budget_report = (
                getattr(partial_budget_result, "report", None)
                if partial_budget_result is not None else None
            )
            record = {
                "schema_version": RECORD_SCHEMA_VERSION,
                "claim_id": claim_id,
                "attempt": attempt,
                "claim": claim["claim"],
                "status": "error",
                "retrieved_evidence": (
                    _serialize_evidence(context_tracker.last_evidence)
                    if context_tracker.last_evidence is not None else None
                ),
                "ordered_evidence": (
                    _serialize_evidence(ordering_tracker.last_evidence)
                    if ordering_tracker.last_evidence is not None else None
                ),
                "ordering_report": (
                    _serialize_ordering_report(ordering_tracker.last_report)
                    if ordering_tracker.last_report is not None else None
                ),
                "selected_evidence": (
                    _serialize_evidence(partial_selected_evidence)
                    if partial_selected_evidence is not None else None
                ),
                "budget_report": _serialize_budget_report(partial_budget_report),
                "response": {
                    "text": partial_response.text,
                    "model": partial_response.model,
                    "finish_reason": partial_response.finish_reason,
                    "request_id": partial_response.request_id,
                } if partial_response is not None else None,
                "provider_usage": {
                    "prompt_tokens": partial_usage.prompt_tokens,
                    "completion_tokens": partial_usage.completion_tokens,
                    "total_tokens": partial_usage.total_tokens,
                } if partial_usage is not None else None,
                "prompt_sha256": (
                    hashlib.sha256(partial_request_text.encode("utf-8")).hexdigest()
                    if partial_request_text else None
                ),
                "error_type": type(exc).__name__,
                "error": _safe_error_message(exc),
                "provider_latency_seconds": provider.last_latency_seconds,
                "elapsed_seconds": time.perf_counter() - started,
            }
            record.update(_serialize_llm_error(exc))
            record["provider_operations"] = provider.operation_metadata()
            if isinstance(provider, _RoutedProvider):
                record["provider_route"] = provider.route_metadata()
            append_jsonl_record(output_path, record)
            existing[key] = record
            processed += 1
            print(
                f"[{position}/{total}] claim={claim_id} ERROR {record['error_type']}: {record['error']}")
            if isinstance(exc, (LLMRateLimitError, LLMProviderUnavailableError, LLMTimeoutError)):
                print("Stopping after an unresolved provider failure; resume the checkpoint when available.")
                break
            if args.fail_fast:
                break
        else:
            record["provider_operations"] = provider.operation_metadata()
            if isinstance(provider, _RoutedProvider):
                record["provider_route"] = provider.route_metadata()
            append_jsonl_record(output_path, record)
            existing[key] = record
            processed += 1
            print(
                f"[{position}/{total}] claim={claim_id} completed elapsed={record['elapsed_seconds']:.2f}s")

    run_config["embedding_cache"] = {
        "stats": embed.stats,
        "verified_identity": embedding_identity,
    }
    attempt_history = _read_jsonl(output_path) if output_path.is_file() else []
    summary = build_summary(
        golds,
        list(existing.values()),
        run_config=run_config,
        attempt_history=attempt_history,
    )
    _write_summary_atomic(summary_path, summary)
    print(f"Checkpoint: {output_path}")
    print(f"Summary: {summary_path}")
    print(
        "Completion: "
        f"{summary['counts']['completed_claims']}/{summary['counts']['total_claims']} "
        f"({summary['counts']['completion_rate']:.1%})"
    )
    print("Run complete:" if summary["complete"]
          else "Run partial; failures remain explicit.")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_evaluation(args)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
