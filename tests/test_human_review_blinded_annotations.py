
import copy

import pytest

from hs.human_review import (
    build_human_review_package,
    evaluate_blinded_human_review,
)


def make_records():
    evidence = {
        "evidence_id": "EV-10",
        "doc_id": "DOC-10",
        "title": "Compound X study",
        "source": "journal-a",
        "sentences": [
            {
                "index": 0,
                "text": "Compound X reduced inflammation.",
            }
        ],
    }

    return [
        {
            "claim_id": 101,
            "status": "completed",
            "claim": "Compound X reduces inflammation.",
            "prediction": {
                "DOC-10": {
                    "label": "SUPPORT",
                    "sentences": [0],
                }
            },
            "retrieved_evidence": [copy.deepcopy(evidence)],
            "ordered_evidence": [copy.deepcopy(evidence)],
            "ordering_report": {
                "input_evidence_ids": ["EV-10"],
                "retained_evidence_ids": ["EV-10"],
                "deduplicated_evidence_ids": [],
                "source_count": 1,
            },
            "selected_evidence": [copy.deepcopy(evidence)],
        },
        {
            "claim_id": 202,
            "status": "completed",
            "claim": "Compound Y causes condition Z.",
            "prediction": {},
            "retrieved_evidence": [],
            "ordered_evidence": [],
            "ordering_report": {
                "input_evidence_ids": [],
                "retained_evidence_ids": [],
                "deduplicated_evidence_ids": [],
                "source_count": 0,
            },
            "selected_evidence": [],
        },
    ]


def make_package(records):
    ids = iter(["rv_a81f3c", "rv_b92e4d"])
    return build_human_review_package(
        records,
        review_id_factory=lambda: next(ids),
    )


def make_annotations():
    return [
        {
            "review_id": "rv_a81f3c",
            "human_verdict": "SUPPORT",
            "citation_judgments": [
                {
                    "citation_id": "C1",
                    "judgment": "SUPPORTS_CLAIM",
                }
            ],
        },
        {
            "review_id": "rv_b92e4d",
            "human_verdict": "NEI",
            "citation_judgments": [],
        },
    ]


def test_blinded_annotations_resolve_through_private_mapping():
    records = make_records()
    package = make_package(records)

    metrics = evaluate_blinded_human_review(
        records,
        package["private_mapping"],
        make_annotations(),
    )

    assert metrics["coverage"]["eligible_claims"] == 2
    assert metrics["coverage"]["reviewed_claims"] == 2
    assert metrics["coverage"]["review_coverage"] == 1.0

    assert metrics["verdict"]["evaluated_claims"] == 2
    assert metrics["verdict"]["correct"] == 2
    assert metrics["verdict"]["agreement"] == 1.0

    assert metrics["citations"]["total"] == 1
    assert metrics["citations"]["faithful"] == 1
    assert metrics["citations"]["relevant"] == 1


def test_blinded_annotations_reject_unknown_review_id():
    records = make_records()
    package = make_package(records)

    annotations = make_annotations()
    annotations[0]["review_id"] = "rv_unknown"

    with pytest.raises(ValueError, match="review_id"):
        evaluate_blinded_human_review(
            records,
            package["private_mapping"],
            annotations,
        )


def test_blinded_annotations_reject_duplicate_review_ids():
    records = make_records()
    package = make_package(records)

    annotations = make_annotations()
    annotations[1]["review_id"] = annotations[0]["review_id"]

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_blinded_human_review(
            records,
            package["private_mapping"],
            annotations,
        )


def test_blinded_annotations_reject_claim_id_injection():
    records = make_records()
    package = make_package(records)

    annotations = make_annotations()
    annotations[0]["claim_id"] = 101

    with pytest.raises(ValueError, match="fields"):
        evaluate_blinded_human_review(
            records,
            package["private_mapping"],
            annotations,
        )


def test_blinded_annotations_reject_incomplete_private_mapping():
    records = make_records()
    package = make_package(records)

    mapping = {
        "schema_version": 1,
        "review_id_to_claim_id": {
            "rv_a81f3c": 101,
        },
    }

    with pytest.raises(ValueError, match="completed claims"):
        evaluate_blinded_human_review(
            records,
            mapping,
            make_annotations()[:1],
        )


def test_blinded_annotations_reject_duplicate_claim_mapping():
    records = make_records()

    mapping = {
        "schema_version": 1,
        "review_id_to_claim_id": {
            "rv_a81f3c": 101,
            "rv_b92e4d": 101,
        },
    }

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_blinded_human_review(
            records,
            mapping,
            make_annotations(),
        )


def test_blinded_annotations_reject_invalid_mapping_schema():
    records = make_records()

    mapping = {
        "schema_version": 2,
        "review_id_to_claim_id": {
            "rv_a81f3c": 101,
            "rv_b92e4d": 202,
        },
    }

    with pytest.raises(ValueError, match="private_mapping"):
        evaluate_blinded_human_review(
            records,
            mapping,
            make_annotations(),
        )
