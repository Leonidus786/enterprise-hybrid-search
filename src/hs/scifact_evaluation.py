"""SciFact-compatible evidence scoring and project-specific verdict metrics.

The official SciFact metrics score document-level labels and sentence-level
rationales. They are intentionally kept separate from the project-specific
three-class claim verdict metrics, where an empty predicted evidence mapping
represents NOT ENOUGH INFO (NEI).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


_ALLOWED_EVIDENCE_LABELS = frozenset({"SUPPORT", "CONTRADICT"})
_CLAIM_VERDICTS = ("SUPPORT", "CONTRADICT", "NEI")


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _validate_claim_id(value: object, *, where: str) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{where} claim id must be a string or integer")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{where} claim id must be non-empty")
    return value


def _validate_doc_id(value: object, *, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} document ID must be a non-empty string")
    return value


def _validate_sentence_indices(value: object, *, where: str) -> list[int]:
    if not _is_sequence(value) or not value:
        raise ValueError(f"{where} sentences must be a non-empty sequence")
    sentences: list[int] = []
    for index in value:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(
                f"{where} sentence indices must be non-negative integers"
            )
        sentences.append(index)
    if len(sentences) != len(set(sentences)):
        raise ValueError(f"{where} contains duplicate sentence indices")
    return sentences


def _validate_claim_sequences(
    golds: object, predictions: object
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if not _is_sequence(golds) or not _is_sequence(predictions):
        raise ValueError("golds and predictions must be sequences")
    gold_rows = list(golds)
    prediction_rows = list(predictions)
    if len(gold_rows) != len(prediction_rows):
        raise ValueError("predictions do not match the number of gold claims")

    for index, (gold, prediction) in enumerate(zip(gold_rows, prediction_rows)):
        if not isinstance(gold, Mapping) or not isinstance(prediction, Mapping):
            raise ValueError(
                f"claim pair at position {index} must contain mappings")
        gold_id = _validate_claim_id(gold.get("id"), where="gold")
        prediction_id = _validate_claim_id(
            prediction.get("id"), where="prediction")
        if gold_id != prediction_id:
            raise ValueError(
                f"predicted claims do not match gold claim order at position {index}: "
                f"{prediction_id!r} != {gold_id!r}"
            )

    gold_ids = [row["id"] for row in gold_rows]
    if len(gold_ids) != len(set(gold_ids)):
        raise ValueError("gold claims contain duplicate claim IDs")
    prediction_ids = [row["id"] for row in prediction_rows]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("predictions contain duplicate claim IDs")
    return gold_rows, prediction_rows


def _normalize_gold_evidence(
    claim: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    raw_evidence = claim.get("evidence")
    if not isinstance(raw_evidence, Mapping):
        raise ValueError("gold claim evidence must be a mapping")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_doc_id, raw_rationales in raw_evidence.items():
        doc_id = _validate_doc_id(raw_doc_id, where="gold")
        if doc_id in normalized:
            raise ValueError(f"duplicate gold evidence document {doc_id!r}")
        if not _is_sequence(raw_rationales) or not raw_rationales:
            raise ValueError(
                f"gold evidence {doc_id!r} must contain at least one rationale"
            )

        labels: set[str] = set()
        rationales: list[set[int]] = []
        seen_sentences: set[int] = set()
        for rationale_index, rationale in enumerate(raw_rationales):
            where = f"gold evidence {doc_id!r} rationale {rationale_index}"
            if not isinstance(rationale, Mapping):
                raise ValueError(f"{where} must be a mapping")
            label = rationale.get("label")
            if not isinstance(label, str) or label not in _ALLOWED_EVIDENCE_LABELS:
                raise ValueError(
                    f"{where} label must be SUPPORT or CONTRADICT"
                )
            labels.add(label)
            sentence_list = _validate_sentence_indices(
                rationale.get("sentences"), where=where
            )
            rationale_set = set(sentence_list)
            overlap = seen_sentences.intersection(rationale_set)
            if overlap:
                raise ValueError(
                    f"overlapping gold rationale sentence indices in {doc_id!r}: "
                    f"{sorted(overlap)}"
                )
            seen_sentences.update(rationale_set)
            rationales.append(rationale_set)

        if len(labels) != 1:
            raise ValueError(
                f"conflicting gold rationale labels for {doc_id!r}")
        normalized[doc_id] = {
            "label": next(iter(labels)),
            "rationales": rationales,
        }
    return normalized


def _normalize_prediction_evidence(
    claim: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    raw_evidence = claim.get("evidence")
    if not isinstance(raw_evidence, Mapping):
        raise ValueError("predicted claim evidence must be a mapping")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_doc_id, raw_prediction in raw_evidence.items():
        doc_id = _validate_doc_id(raw_doc_id, where="prediction")
        if doc_id in normalized:
            raise ValueError(
                f"duplicate predicted evidence document {doc_id!r}")
        if not isinstance(raw_prediction, Mapping):
            raise ValueError(
                f"predicted evidence {doc_id!r} must be a mapping")
        fields = set(raw_prediction)
        if fields != {"label", "sentences"}:
            raise ValueError(
                f"predicted evidence {doc_id!r} must contain exactly "
                "label and sentences"
            )
        label = raw_prediction["label"]
        if not isinstance(label, str) or label not in _ALLOWED_EVIDENCE_LABELS:
            raise ValueError("prediction label must be SUPPORT or CONTRADICT")
        sentences = _validate_sentence_indices(
            raw_prediction["sentences"], where=f"prediction evidence {doc_id!r}"
        )
        normalized[doc_id] = {"label": label, "sentences": sentences}
    return normalized


def _f1_counts(gold: int, retrieved: int, correct: int, title: str) -> dict[str, float]:
    precision = _safe_divide(correct, retrieved)
    recall = _safe_divide(correct, gold)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return {
        f"{title}_precision": precision,
        f"{title}_recall": recall,
        f"{title}_f1": f1,
    }


class SciFactEvaluator:
    """Score predictions with the official SciFact abstract/sentence rules.

    Input gold claims use the original SciFact schema, where each document maps
    to a list of ``{"sentences": [...], "label": ...}`` rationale records.
    Predictions use the official schema, where each document maps to one
    ``{"sentences": [...], "label": ...}`` record. Claim order must match.

    ``verbose=True`` returns precision, recall and F1 for all four metrics;
    the default returns only the four official F1 values.
    """

    def __init__(self, verbose: bool = False) -> None:
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be a boolean")
        self.verbose = verbose
        self.max_abstract_sentences = 3

    def evaluate(
        self,
        golds: Sequence[Mapping[str, Any]],
        predictions: Sequence[Mapping[str, Any]],
    ) -> dict[str, float]:
        gold_rows, prediction_rows = _validate_claim_sequences(
            golds, predictions)

        abstract_gold = 0
        abstract_retrieved = 0
        abstract_correct_label = 0
        abstract_correct_rationalized = 0
        sentence_gold = 0
        sentence_retrieved = 0
        sentence_correct_selection = 0
        sentence_correct_label = 0

        for gold_claim, prediction_claim in zip(gold_rows, prediction_rows):
            gold_evidence = _normalize_gold_evidence(gold_claim)
            predicted_evidence = _normalize_prediction_evidence(
                prediction_claim)

            abstract_gold += len(gold_evidence)
            for gold_doc in gold_evidence.values():
                sentence_gold += sum(
                    len(rationale) for rationale in gold_doc["rationales"]
                )

            for doc_id, predicted_doc in predicted_evidence.items():
                abstract_retrieved += 1
                sentence_retrieved += len(predicted_doc["sentences"])

                gold_doc = gold_evidence.get(doc_id)
                if gold_doc is None:
                    continue

                is_correct_label = predicted_doc["label"] == gold_doc["label"]
                if is_correct_label:
                    abstract_correct_label += 1

                    shortest_rationale = min(
                        len(rationale) for rationale in gold_doc["rationales"]
                    )
                    abstract_limit = max(
                        self.max_abstract_sentences, shortest_rationale
                    )
                    predicted_prefix = set(
                        predicted_doc["sentences"][:abstract_limit]
                    )
                    if any(
                        rationale.issubset(predicted_prefix)
                        for rationale in gold_doc["rationales"]
                    ):
                        abstract_correct_rationalized += 1

                predicted_sentence_set = set(predicted_doc["sentences"])
                correctly_selected = 0
                for sentence_index in predicted_sentence_set:
                    containing_rationales = [
                        rationale
                        for rationale in gold_doc["rationales"]
                        if sentence_index in rationale
                    ]
                    # Gold rationale sets must be disjoint; this is checked
                    # before scoring to reproduce the official scorer's premise.
                    if len(containing_rationales) > 1:
                        raise ValueError(
                            f"overlapping gold rationale sets for {doc_id!r}"
                        )
                    if containing_rationales and containing_rationales[0].issubset(
                        predicted_sentence_set
                    ):
                        correctly_selected += 1

                sentence_correct_selection += correctly_selected
                if is_correct_label:
                    sentence_correct_label += correctly_selected

        result: dict[str, float] = {}
        result.update(
            _f1_counts(
                abstract_gold,
                abstract_retrieved,
                abstract_correct_label,
                "abstract_label_only",
            )
        )
        result.update(
            _f1_counts(
                abstract_gold,
                abstract_retrieved,
                abstract_correct_rationalized,
                "abstract_rationalized",
            )
        )
        result.update(
            _f1_counts(
                sentence_gold,
                sentence_retrieved,
                sentence_correct_selection,
                "sentence_selection",
            )
        )
        result.update(
            _f1_counts(
                sentence_gold,
                sentence_retrieved,
                sentence_correct_label,
                "sentence_label",
            )
        )

        if not self.verbose:
            result = {
                key: value for key, value in result.items() if key.endswith("_f1")
            }
        return result


def evaluate_citation_support(golds: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure sentence-level citation support against SciFact gold rationales.

    Each citation is identified by claim ID, document ID, evidence label and
    sentence index. This complements, but does not replace, the official
    complete-rationale SciFact metrics.
    """
    gold_rows, prediction_rows = _validate_claim_sequences(golds, predictions)
    gold_citations: set[tuple[str | int, str, str, int]] = set()
    predicted_citations: set[tuple[str | int, str, str, int]] = set()
    for gold_claim, prediction_claim in zip(gold_rows, prediction_rows):
        claim_id = gold_claim["id"]
        for doc_id, doc in _normalize_gold_evidence(gold_claim).items():
            for rationale in doc["rationales"]:
                for sentence_index in rationale:
                    gold_citations.add(
                        (claim_id, doc_id, doc["label"], sentence_index))
        for doc_id, doc in _normalize_prediction_evidence(prediction_claim).items():
            for sentence_index in doc["sentences"]:
                predicted_citations.add(
                    (claim_id, doc_id, doc["label"], sentence_index))
    supported = len(gold_citations & predicted_citations)
    predicted_count = len(predicted_citations)
    gold_count = len(gold_citations)
    precision = supported / predicted_count if predicted_count else None

    recall = supported / gold_count if gold_count else None

    f1_denominator = predicted_count + gold_count
    f1 = (
        2 * supported / f1_denominator
        if f1_denominator
        else None
    )
    return {"gold_citations": gold_count, "predicted_citations": predicted_count, "supported_citations": supported, "precision": precision, "recall": recall, "f1": f1}


def _claim_verdict(evidence: Mapping[str, Mapping[str, Any]], *, where: str) -> str:
    labels = {item["label"] for item in evidence.values()}
    if not labels:
        return "NEI"
    if len(labels) != 1:
        raise ValueError(
            f"{where} contains conflicting document labels; "
            "expected a single claim verdict"
        )
    return next(iter(labels))


def evaluate_claim_verdicts(
    golds: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute project-specific SUPPORT/CONTRADICT/NEI claim metrics.

    A claim with no gold evidence is NEI. A prediction with an empty evidence
    mapping is also NEI. Non-empty evidence documents must agree on one label;
    mixed document labels cannot be silently collapsed into a claim verdict.
    This metric is separate from the official SciFact evidence scorer.
    """
    gold_rows, prediction_rows = _validate_claim_sequences(golds, predictions)
    confusion = {
        gold_label: {pred_label: 0 for pred_label in _CLAIM_VERDICTS}
        for gold_label in _CLAIM_VERDICTS
    }

    for gold_claim, prediction_claim in zip(gold_rows, prediction_rows):
        gold_evidence = _normalize_gold_evidence(gold_claim)
        prediction_evidence = _normalize_prediction_evidence(prediction_claim)
        gold_verdict = _claim_verdict(gold_evidence, where="gold claim")
        predicted_verdict = _claim_verdict(
            prediction_evidence, where="predicted claim"
        )
        confusion[gold_verdict][predicted_verdict] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    correct = sum(confusion[label][label] for label in _CLAIM_VERDICTS)
    for label in _CLAIM_VERDICTS:
        true_positive = confusion[label][label]
        false_positive = sum(
            confusion[other][label] for other in _CLAIM_VERDICTS if other != label
        )
        false_negative = sum(
            confusion[label][other] for other in _CLAIM_VERDICTS if other != label
        )
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        f1 = _safe_divide(2 * precision * recall, precision + recall)
        support = sum(confusion[label].values())
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)

    return {
        "accuracy": _safe_divide(correct, len(gold_rows)),
        "macro_f1": sum(f1_values) / len(_CLAIM_VERDICTS),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "labels": list(_CLAIM_VERDICTS),
        "total_claims": len(gold_rows),
    }
