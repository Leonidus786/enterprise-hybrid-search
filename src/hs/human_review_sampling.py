
from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any


_LABELS = ("SUPPORT", "CONTRADICT", "NEI")


def _rows(value: object, name: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray)
    ):
        raise ValueError(f"{name} must be a sequence")
    return list(value)


def _claim_key(value: object, where: str) -> tuple[str, str | int]:
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a string or integer")

    if isinstance(value, int):
        return ("int", value)

    if isinstance(value, str) and value.strip():
        return ("str", value)

    raise ValueError(f"{where} must be a non-empty string or integer")


def _claim_token(key: tuple[str, str | int]) -> str:
    return f"{key[0]}:{key[1]}"


def _gold_verdict(gold: Mapping[str, Any], where: str) -> str:
    evidence = gold.get("evidence")

    if not isinstance(evidence, Mapping):
        raise ValueError(f"{where} evidence must be a mapping")

    if not evidence:
        return "NEI"

    labels: set[str] = set()

    for doc_id, rationales in evidence.items():
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{where} has an invalid evidence document ID")

        rationale_rows = _rows(rationales, f"{where} rationales")

        for rationale in rationale_rows:
            if not isinstance(rationale, Mapping):
                raise ValueError(f"{where} rationale must be a mapping")

            label = rationale.get("label")
            if label not in ("SUPPORT", "CONTRADICT"):
                raise ValueError(f"{where} has an invalid evidence label")

            labels.add(label)

    if not labels:
        raise ValueError(f"{where} contains evidence without rationale labels")

    if len(labels) != 1:
        raise ValueError(f"{where} has conflicting gold verdict labels")

    return next(iter(labels))


def _allocate(
    sample_size: int,
    population: Mapping[str, int],
) -> dict[str, int]:
    total = sum(population.values())

    if total == 0:
        raise ValueError("no completed claims are eligible for sampling")

    exact = {
        label: sample_size * population[label] / total
        for label in _LABELS
    }
    allocation = {
        label: int(exact[label])
        for label in _LABELS
    }

    remaining = sample_size - sum(allocation.values())

    priority = sorted(
        _LABELS,
        key=lambda label: (
            -(exact[label] - allocation[label]),
            _LABELS.index(label),
        ),
    )

    for label in priority:
        if remaining == 0:
            break
        if allocation[label] < population[label]:
            allocation[label] += 1
            remaining -= 1

    if remaining:
        raise ValueError("could not allocate the requested sample size")

    return allocation


def select_stratified_human_review_sample(
    golds: object,
    records: object,
    *,
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    """Select a deterministic proportional sample from latest completed claims.

    Fold checkpoint events before calling; duplicate claim IDs are rejected.

    SHA-256 ranking makes selection independent of Python's random module
    implementation. The returned sampling manifest contains private claim IDs
    and gold strata and must not be included in the reviewer-facing export.
    """
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or sample_size < 1
    ):
        raise ValueError("sample_size must be a positive integer")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    gold_rows = _rows(golds, "golds")
    record_rows = _rows(records, "records")

    gold_by_key: dict[tuple[str, str | int], Mapping[str, Any]] = {}
    verdict_by_key: dict[tuple[str, str | int], str] = {}

    for position, gold in enumerate(gold_rows):
        where = f"gold at position {position}"

        if not isinstance(gold, Mapping):
            raise ValueError(f"{where} must be a mapping")

        key = _claim_key(gold.get("id"), f"{where} ID")

        if key in gold_by_key:
            raise ValueError(f"duplicate gold claim ID: {key[1]!r}")

        gold_by_key[key] = gold
        verdict_by_key[key] = _gold_verdict(gold, where)

    records_by_key: dict[
        tuple[str, str | int], Mapping[str, Any]
    ] = {}

    for position, record in enumerate(record_rows):
        where = f"record at position {position}"

        if not isinstance(record, Mapping):
            raise ValueError(f"{where} must be a mapping")

        key = _claim_key(record.get("claim_id"), f"{where} claim_id")

        if key not in gold_by_key:
            raise ValueError(f"{where} has an unknown claim ID")

        if key in records_by_key:
            raise ValueError(f"duplicate record claim ID: {key[1]!r}")

        status = record.get("status")
        if status not in ("completed", "error", "started"):
            raise ValueError(f"{where} has an invalid status")

        records_by_key[key] = record

    eligible_by_verdict: dict[str, list[tuple[Any, Mapping[str, Any]]]] = {
        label: [] for label in _LABELS
    }

    error_count = 0
    interrupted_count = 0

    for key, record in records_by_key.items():
        if record["status"] == "error":
            error_count += 1
            continue

        if record["status"] == "started":
            interrupted_count += 1
            continue

        verdict = verdict_by_key[key]
        eligible_by_verdict[verdict].append((key, record))

    population = {
        label: len(eligible_by_verdict[label])
        for label in _LABELS
    }

    eligible_count = sum(population.values())

    if sample_size > eligible_count:
        raise ValueError(
            f"sample_size exceeds eligible completed claims: {eligible_count}"
        )

    allocation = _allocate(sample_size, population)
    selected: list[tuple[tuple[str, str | int], Mapping[str, Any]]] = []

    seed_text = str(seed)

    for label in _LABELS:
        ranked = sorted(
            eligible_by_verdict[label],
            key=lambda pair: sha256(
                f"{seed_text}\0{label}\0{_claim_token(pair[0])}".encode(
                    "utf-8"
                )
            ).digest(),
        )
        selected.extend(ranked[:allocation[label]])

    selected.sort(
        key=lambda pair: sha256(
            f"{seed_text}\0order\0{_claim_token(pair[0])}".encode("utf-8")
        ).digest()
    )

    selected_records = [
        dict(record)
        for _, record in selected
    ]

    selected_claim_ids = [
        key[1]
        for key, _ in selected
    ]

    manifest = {
        "schema_version": 1,
        "method": "sha256_ranked_proportional_stratified_without_replacement",
        "seed": seed,
        "population_claims": len(gold_rows),
        "eligible_completed_claims": eligible_count,
        "error_claims": error_count,
        "interrupted_claims": interrupted_count,
        "missing_claims": len(gold_rows) - len(records_by_key),
        "sample_size": sample_size,
        "population_by_verdict": population,
        "sampled_by_verdict": allocation,
        "selected_claim_ids": selected_claim_ids,
    }

    return {
        "records": selected_records,
        "sampling_manifest": manifest,
    }
