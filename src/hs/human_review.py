
"""Blinded human review and citation-faithfulness evaluation for SciFact RAG."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


_VERDICTS = frozenset({"SUPPORT", "CONTRADICT", "NEI", "UNCERTAIN"})
_LABELS = frozenset({"SUPPORT", "CONTRADICT"})
_JUDGMENTS = frozenset({
    "SUPPORTS_CLAIM",
    "CONTRADICTS_CLAIM",
    "IRRELEVANT",
    "INSUFFICIENT",
})
_RELEVANT = frozenset({"SUPPORTS_CLAIM", "CONTRADICTS_CLAIM"})


def _sequence(value: object, name: str) -> tuple:
    if (
        isinstance(value, (str, bytes, bytearray, Mapping))
        or not isinstance(value, Sequence)
    ):
        raise ValueError(f"{name} must be a sequence")
    return tuple(value)


def _claim_id(value: object, where: str) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{where} claim_id must be a string or integer")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{where} claim_id must be non-empty")
    return value


def _nonempty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _prepare_records(records: object) -> list[dict[str, Any]]:
    """Validate completed records and build reviewer-safe citation items."""
    rows = _sequence(records, "records")
    seen_claim_ids: set[str | int] = set()
    prepared: list[dict[str, Any]] = []

    for position, record in enumerate(rows):
        where = f"record at position {position}"
        if not isinstance(record, Mapping):
            raise ValueError(f"{where} must be a mapping")

        claim_id = _claim_id(record.get("claim_id"), where)
        if claim_id in seen_claim_ids:
            raise ValueError(f"duplicate record claim_id: {claim_id!r}")
        seen_claim_ids.add(claim_id)

        status = record.get("status")
        if status not in ("completed", "error", "started"):
            raise ValueError(f"{where} has invalid status")

        # Failed or interrupted requests are not human-reviewed.
        if status != "completed":
            continue

        claim = _nonempty_string(record.get("claim"), f"{where} claim")
        prediction = record.get("prediction")
        if not isinstance(prediction, Mapping):
            raise ValueError(f"{where} prediction must be a mapping")

        selected_rows = _sequence(
            record.get("selected_evidence"),
            f"{where} selected_evidence",
        )

        evidence_by_doc: dict[str, Mapping[str, Any]] = {}
        for evidence_position, evidence in enumerate(selected_rows):
            evidence_where = (
                f"{where} selected_evidence[{evidence_position}]"
            )
            if not isinstance(evidence, Mapping):
                raise ValueError(f"{evidence_where} must be a mapping")

            doc_id = _nonempty_string(
                evidence.get("doc_id"), f"{evidence_where} doc_id"
            )
            evidence_id = _nonempty_string(
                evidence.get("evidence_id"), f"{evidence_where} evidence_id"
            )
            if doc_id in evidence_by_doc:
                raise ValueError(
                    f"{where} contains duplicate selected evidence document {doc_id!r}"
                )

            sentence_rows = _sequence(
                evidence.get("sentences"),
                f"{evidence_where} sentences",
            )
            sentence_by_index: dict[int, str] = {}
            for sentence_position, sentence in enumerate(sentence_rows):
                sentence_where = (
                    f"{evidence_where} sentence[{sentence_position}]"
                )
                if not isinstance(sentence, Mapping):
                    raise ValueError(f"{sentence_where} must be a mapping")

                index = sentence.get("index")
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                ):
                    raise ValueError(
                        f"{sentence_where} index must be a non-negative integer"
                    )
                if index in sentence_by_index:
                    raise ValueError(
                        f"{evidence_where} contains duplicate sentence index"
                    )
                sentence_by_index[index] = _nonempty_string(
                    sentence.get("text"), f"{sentence_where} text"
                )

            evidence_by_doc[doc_id] = {
                "evidence_id": evidence_id,
                "title": evidence.get("title"),
                "source": evidence.get("source"),
                "sentences": sentence_by_index,
            }

        citations: list[dict[str, Any]] = []
        predicted_labels: set[str] = set()

        for raw_doc_id, raw_prediction in prediction.items():
            doc_id = _nonempty_string(
                raw_doc_id, f"{where} prediction document ID"
            )
            if not isinstance(raw_prediction, Mapping):
                raise ValueError(
                    f"{where} prediction for {doc_id!r} must be a mapping"
                )
            if set(raw_prediction) != {"label", "sentences"}:
                raise ValueError(
                    f"{where} prediction for {doc_id!r} must contain label and sentences"
                )

            label = raw_prediction["label"]
            if not isinstance(label, str) or label not in _LABELS:
                raise ValueError(
                    f"{where} prediction label must be SUPPORT or CONTRADICT"
                )
            predicted_labels.add(label)

            selected = evidence_by_doc.get(doc_id)
            if selected is None:
                raise ValueError(
                    f"{where} prediction cites document {doc_id!r} "
                    "outside selected evidence"
                )

            indices = _sequence(
                raw_prediction["sentences"],
                f"{where} prediction sentences",
            )
            if not indices:
                raise ValueError(
                    f"{where} prediction sentences must not be empty"
                )

            seen_indices: set[int] = set()
            for index in indices:
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                ):
                    raise ValueError(
                        f"{where} predicted sentence indices must be non-negative integers"
                    )
                if index in seen_indices:
                    raise ValueError(
                        f"{where} contains duplicate predicted sentence index"
                    )
                seen_indices.add(index)

                text = selected["sentences"].get(index)
                if text is None:
                    raise ValueError(
                        f"{where} citation sentence {index} is absent "
                        "from selected evidence"
                    )

                citation_number = len(citations) + 1
                citations.append({
                    "citation_id": f"C{citation_number}",
                    "evidence_id": selected["evidence_id"],
                    "doc_id": doc_id,
                    "title": selected["title"],
                    "source": selected["source"],
                    "sentence_index": index,
                    "text": text,
                })

        if len(predicted_labels) > 1:
            raise ValueError(
                f"{where} has conflicting claim-level prediction labels"
            )

        predicted_verdict = (
            next(iter(predicted_labels)) if predicted_labels else "NEI"
        )

        prepared.append({
            "claim_id": claim_id,
            "claim": claim,
            "citations": citations,
            "_predicted_verdict": predicted_verdict,
        })

    return prepared


def build_human_review_items(records: object) -> dict[str, Any]:
    """Create a review export without model verdicts or SciFact gold labels.

    Each C1/C2 citation handle is local to its claim. Only sentence indices
    actually cited in the model prediction and present in selected evidence
    are exported.
    """
    prepared = _prepare_records(records)

    return {
        "schema_version": 1,
        "review_items": [
            {
                "claim_id": item["claim_id"],
                "claim": item["claim"],
                "citations": item["citations"],
            }
            for item in prepared
        ],
    }


def evaluate_human_review(
    records: object,
    annotations: object,
) -> dict[str, Any]:
    """Evaluate human annotations against model predictions.

    Faithfulness means the cited sentence direction agrees with the model's
    predicted verdict: SUPPORT -> SUPPORTS_CLAIM, CONTRADICT ->
    CONTRADICTS_CLAIM. Relevance counts either directional judgment.
    These are human-annotation metrics, not independent ground-truth proof.
    """
    prepared = _prepare_records(records)
    by_claim_id = {item["claim_id"]: item for item in prepared}

    annotation_rows = _sequence(annotations, "annotations")
    seen_annotations: set[str | int] = set()
    normalized_annotations: list[tuple[dict[str,
                                            Any], str, list[tuple[str, str]]]] = []

    for position, annotation in enumerate(annotation_rows):
        where = f"annotation at position {position}"
        if not isinstance(annotation, Mapping):
            raise ValueError(f"{where} must be a mapping")
        if set(annotation) != {
            "claim_id", "human_verdict", "citation_judgments"
        }:
            raise ValueError(f"{where} has unsupported or missing fields")

        claim_id = _claim_id(annotation["claim_id"], where)
        if claim_id in seen_annotations:
            raise ValueError(f"duplicate annotation for claim {claim_id!r}")
        seen_annotations.add(claim_id)

        item = by_claim_id.get(claim_id)
        if item is None:
            raise ValueError(
                f"{where} refers to an unknown or non-completed claim"
            )

        verdict = annotation["human_verdict"]
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            raise ValueError(
                f"{where} human_verdict must be SUPPORT, CONTRADICT, NEI or UNCERTAIN"
            )

        raw_judgments = _sequence(
            annotation["citation_judgments"],
            f"{where} citation_judgments",
        )

        expected_ids = {
            citation["citation_id"] for citation in item["citations"]
        }
        seen_citation_ids: set[str] = set()
        judgments: list[tuple[str, str]] = []

        for citation_position, raw_judgment in enumerate(raw_judgments):
            citation_where = (
                f"{where} citation_judgments[{citation_position}]"
            )
            if not isinstance(raw_judgment, Mapping):
                raise ValueError(f"{citation_where} must be a mapping")
            if set(raw_judgment) != {"citation_id", "judgment"}:
                raise ValueError(
                    f"{citation_where} must contain citation_id and judgment"
                )

            citation_id = _nonempty_string(
                raw_judgment["citation_id"],
                f"{citation_where} citation_id",
            )
            if citation_id in seen_citation_ids:
                raise ValueError(
                    f"{where} contains duplicate citation judgment {citation_id!r}"
                )
            seen_citation_ids.add(citation_id)

            if citation_id not in expected_ids:
                raise ValueError(
                    f"{where} contains unknown citation {citation_id!r}"
                )

            judgment = raw_judgment["judgment"]
            if not isinstance(judgment, str) or judgment not in _JUDGMENTS:
                raise ValueError(
                    f"{citation_where} has an invalid citation judgment"
                )
            judgments.append((citation_id, judgment))

        if seen_citation_ids != expected_ids:
            missing = sorted(expected_ids - seen_citation_ids)
            raise ValueError(
                f"{where} is missing citation judgments: {missing}"
            )

        normalized_annotations.append((item, verdict, judgments))

    reviewed_count = len(normalized_annotations)
    eligible_count = len(prepared)
    uncertain_count = sum(
        verdict == "UNCERTAIN"
        for _, verdict, _ in normalized_annotations
    )

    evaluated = [
        (item, verdict)
        for item, verdict, _ in normalized_annotations
        if verdict != "UNCERTAIN"
    ]
    correct = sum(
        verdict == item["_predicted_verdict"]
        for item, verdict in evaluated
    )

    total_citations = sum(len(item["citations"])
                          for item, _, _ in normalized_annotations)
    judged_citations = 0
    faithful = 0
    relevant = 0

    for item, _, judgments in normalized_annotations:
        predicted_verdict = item["_predicted_verdict"]
        for _, judgment in judgments:
            judged_citations += 1

            if judgment in _RELEVANT:
                relevant += 1

            expected_judgment = {
                "SUPPORT": "SUPPORTS_CLAIM",
                "CONTRADICT": "CONTRADICTS_CLAIM",
            }.get(predicted_verdict)

            if expected_judgment is not None and judgment == expected_judgment:
                faithful += 1

    unsupported = judged_citations - relevant

    return {
        "coverage": {
            "eligible_claims": eligible_count,
            "reviewed_claims": reviewed_count,
            "unreviewed_claims": eligible_count - reviewed_count,
            "review_coverage": (
                reviewed_count / eligible_count if eligible_count else None
            ),
        },
        "verdict": {
            "evaluated_claims": len(evaluated),
            "uncertain_claims": uncertain_count,
            "correct": correct,
            "agreement": correct / len(evaluated) if evaluated else None,
        },
        "citations": {
            "total": total_citations,
            "judged": judged_citations,
            "faithful": faithful,
            "relevant": relevant,
            "unsupported": unsupported,
            "faithfulness_precision": (
                faithful / judged_citations if judged_citations else None
            ),
            "relevance_precision": (
                relevant / judged_citations if judged_citations else None
            ),
        },
    }


def _validate_review_record_provenance(record: Mapping[str, Any]) -> None:
    """Validate retrieval, ordering and selected-evidence lineage."""
    from scripts.run_scifact_rag_eval import (
        _validate_evidence_provenance,
        _validate_selected_evidence_citations,
    )

    prediction = record.get("prediction")
    if not isinstance(prediction, Mapping):
        raise ValueError(
            "completed review record prediction must be a mapping")

    _validate_evidence_provenance(
        record.get("retrieved_evidence"),
        record.get("ordered_evidence"),
        record.get("ordering_report"),
        record.get("selected_evidence"),
        claim_id=record.get("claim_id"),
    )

    _validate_selected_evidence_citations(
        prediction,
        record.get("selected_evidence"),
        claim_id=record.get("claim_id"),
    )


def build_human_review_package(
    records: object,
    *,
    review_id_factory=None,
) -> dict[str, Any]:
    """Build a prediction-blinded reviewer export and separate private mapping.

    The private mapping must be stored and shared separately from the
    reviewer export. The caller is responsible for protecting that mapping.
    """
    import secrets

    if review_id_factory is None:
        def review_id_factory(): return "rv_" + secrets.token_hex(16)

    if not callable(review_id_factory):
        raise TypeError("review_id_factory must be callable")

    rows = _sequence(records, "records")

    for position, record in enumerate(rows):
        if not isinstance(record, Mapping):
            raise ValueError(
                f"record at position {position} must be a mapping")

        if record.get("status") == "completed":
            _validate_review_record_provenance(record)

    prepared = _prepare_records(rows)

    reviewer_items: list[dict[str, Any]] = []
    private_mapping: dict[str, int | str] = {}

    for item in prepared:
        review_id = review_id_factory()

        if (
            not isinstance(review_id, str)
            or not review_id.strip()
            or not review_id.startswith("rv_")
        ):
            raise ValueError(
                "generated review_id must be a non-empty opaque rv_ ID")

        if review_id in private_mapping:
            raise ValueError(f"duplicate review_id generated: {review_id!r}")

        claim_id = item["claim_id"]
        if review_id == str(claim_id):
            raise ValueError("review_id must not expose the original claim_id")

        private_mapping[review_id] = claim_id

        reviewer_items.append({
            "review_id": review_id,
            "claim": item["claim"],
            "citations": item["citations"],
        })

    return {
        "reviewer_export": {
            "schema_version": 1,
            "review_items": reviewer_items,
        },
        "private_mapping": {
            "schema_version": 1,
            "review_id_to_claim_id": private_mapping,
        },
    }


def evaluate_blinded_human_review(
    records: object,
    private_mapping: object,
    annotations: object,
) -> dict[str, Any]:
    """Resolve reviewer-facing IDs through the private mapping.

    Reviewer annotations must contain review_id, never claim_id.
    The private mapping is supplied separately by the authorized evaluator.
    """
    prepared = _prepare_records(records)

    if not isinstance(private_mapping, Mapping):
        raise ValueError("private_mapping must be a mapping")

    if set(private_mapping) != {
        "schema_version",
        "review_id_to_claim_id",
    }:
        raise ValueError("private_mapping has unsupported or missing fields")

    if private_mapping["schema_version"] != 1:
        raise ValueError("private_mapping has an unsupported schema version")

    raw_mapping = private_mapping["review_id_to_claim_id"]
    if not isinstance(raw_mapping, Mapping):
        raise ValueError("review_id_to_claim_id must be a mapping")

    review_to_claim: dict[str, str | int] = {}
    seen_claim_ids: set[str | int] = set()

    for raw_review_id, raw_claim_id in raw_mapping.items():
        review_id = _nonempty_string(
            raw_review_id,
            "private mapping review_id",
        )

        if not review_id.startswith("rv_"):
            raise ValueError("private mapping contains an invalid review_id")

        claim_id = _claim_id(
            raw_claim_id,
            "private mapping claim_id",
        )

        if claim_id in seen_claim_ids:
            raise ValueError("private mapping contains duplicate claim IDs")

        seen_claim_ids.add(claim_id)
        review_to_claim[review_id] = claim_id

    eligible_claim_ids = {
        item["claim_id"] for item in prepared
    }

    if seen_claim_ids != eligible_claim_ids:
        raise ValueError(
            "private mapping must cover exactly the eligible completed claims"
        )

    annotation_rows = _sequence(annotations, "annotations")
    resolved_annotations: list[dict[str, Any]] = []
    seen_review_ids: set[str] = set()

    for position, annotation in enumerate(annotation_rows):
        where = f"annotation at position {position}"

        if not isinstance(annotation, Mapping):
            raise ValueError(f"{where} must be a mapping")

        if set(annotation) != {
            "review_id",
            "human_verdict",
            "citation_judgments",
        }:
            raise ValueError(
                f"{where} has unsupported or missing fields"
            )

        review_id = _nonempty_string(
            annotation["review_id"],
            f"{where} review_id",
        )

        if review_id in seen_review_ids:
            raise ValueError(
                f"{where} contains duplicate review_id {review_id!r}"
            )
        seen_review_ids.add(review_id)

        claim_id = review_to_claim.get(review_id)
        if claim_id is None:
            raise ValueError(
                f"{where} refers to an unknown review_id"
            )

        resolved_annotations.append({
            "claim_id": claim_id,
            "human_verdict": annotation["human_verdict"],
            "citation_judgments": annotation["citation_judgments"],
        })

    return evaluate_human_review(records, resolved_annotations)


def write_human_review_package(
    package: object,
    *,
    reviewer_export_path: str,
    private_mapping_path: str,
) -> dict[str, str]:
    """Persist public reviewer data and private mapping into separate directories.

    Existing files are never overwritten. Directory access permissions must
    be configured separately by the operator.
    """
    import json
    import os
    import tempfile
    from pathlib import Path

    if not isinstance(package, Mapping) or set(package) != {
        "reviewer_export",
        "private_mapping",
    }:
        raise ValueError(
            "package must contain reviewer_export and private_mapping")

    reviewer_export = package["reviewer_export"]
    private_mapping = package["private_mapping"]

    if not isinstance(reviewer_export, Mapping):
        raise ValueError("reviewer_export must be a mapping")

    if not isinstance(private_mapping, Mapping):
        raise ValueError("private_mapping must be a mapping")

    if reviewer_export.get("schema_version") != 1:
        raise ValueError("reviewer_export has an unsupported schema version")

    if private_mapping.get("schema_version") != 1:
        raise ValueError("private_mapping has an unsupported schema version")

    if set(reviewer_export) != {"schema_version", "review_items"}:
        raise ValueError("reviewer_export has unsupported fields")

    if set(private_mapping) != {
        "schema_version",
        "review_id_to_claim_id",
    }:
        raise ValueError("private_mapping has unsupported fields")

    items = _sequence(reviewer_export["review_items"], "review_items")
    raw_mapping = private_mapping["review_id_to_claim_id"]

    if not isinstance(raw_mapping, Mapping):
        raise ValueError("private review mapping must be a mapping")

    review_ids: list[str] = []
    for position, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"review item {position} must be a mapping")

        if set(item) != {"review_id", "claim", "citations"}:
            raise ValueError(
                "review item contains unsupported blinding fields")

        review_id = _nonempty_string(
            item["review_id"],
            f"review item {position} review_id",
        )
        if not review_id.startswith("rv_") or review_id in review_ids:
            raise ValueError("review IDs must be unique opaque rv_ IDs")

        _nonempty_string(item["claim"], f"review item {position} claim")
        _sequence(item["citations"], f"review item {position} citations")
        review_ids.append(review_id)

    def has_sensitive_key(value: object) -> bool:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if isinstance(key, str) and key.lower() in {
                    "claim_id",
                    "prediction",
                    "predicted_verdict",
                    "predicted_label",
                    "gold",
                    "gold_label",
                    "gold_evidence",
                }:
                    return True
                if has_sensitive_key(nested):
                    return True
        elif isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return any(has_sensitive_key(item) for item in value)
        return False

    if has_sensitive_key(reviewer_export):
        raise ValueError("reviewer_export violates prediction blinding")

    mapping_ids = list(raw_mapping.keys())
    if len(mapping_ids) != len(set(mapping_ids)) or set(mapping_ids) != set(
        review_ids
    ):
        raise ValueError("private mapping IDs must match reviewer export IDs")

    claim_ids = [
        _claim_id(value, "private mapping claim_id")
        for value in raw_mapping.values()
    ]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("private mapping contains duplicate claim IDs")

    public_path = Path(reviewer_export_path).expanduser().resolve()
    private_path = Path(private_mapping_path).expanduser().resolve()

    if public_path == private_path:
        raise ValueError("reviewer and private mapping paths must differ")

    public_dir = public_path.parent
    private_dir = private_path.parent

    if (
        public_dir == private_dir
        or public_dir in private_dir.parents
        or private_dir in public_dir.parents
    ):
        raise ValueError(
            "reviewer export and private mapping must use separate directories"
        )

    if not public_dir.is_dir() or not private_dir.is_dir():
        raise FileNotFoundError("both output directories must already exist")

    if public_path.exists() or private_path.exists():
        raise FileExistsError(
            "refusing to overwrite an existing review package")

    outputs = [
        (public_path, reviewer_export),
        (private_path, private_mapping),
    ]

    temporary_paths: list[Path] = []
    published_paths: list[Path] = []

    try:
        for destination, payload in outputs:
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=str(destination.parent),
            )
            temp_path = Path(temp_name)
            temporary_paths.append(temp_path)

            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(
                    payload,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())

        for temp_path, (destination, _) in zip(temporary_paths, outputs):
            if destination.exists():
                raise FileExistsError(
                    f"refusing to overwrite {destination}"
                )
            os.rename(temp_path, destination)
            published_paths.append(destination)

    except Exception:
        for destination in published_paths:
            destination.unlink(missing_ok=True)
        raise

    finally:
        for temp_path in temporary_paths:
            temp_path.unlink(missing_ok=True)

    return {
        "reviewer_export_path": str(public_path),
        "private_mapping_path": str(private_path),
    }
