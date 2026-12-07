
import copy

import pytest

from hs.human_review import build_human_review_package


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


def test_review_package_separates_public_export_and_private_mapping():
    ids = iter(["rv_a81f3c", "rv_b92e4d"])

    package = build_human_review_package(
        make_records(),
        review_id_factory=lambda: next(ids),
    )

    assert set(package) == {"reviewer_export", "private_mapping"}

    reviewer_export = package["reviewer_export"]
    private_mapping = package["private_mapping"]

    assert reviewer_export["schema_version"] == 1
    assert private_mapping["schema_version"] == 1

    assert private_mapping["review_id_to_claim_id"] == {
        "rv_a81f3c": 101,
        "rv_b92e4d": 202,
    }

    items = reviewer_export["review_items"]

    assert [item["review_id"] for item in items] == [
        "rv_a81f3c",
        "rv_b92e4d",
    ]

    assert all("claim_id" not in item for item in items)
    assert "claim_id" not in str(reviewer_export)
    assert "prediction" not in str(reviewer_export)
    assert "predicted_verdict" not in str(reviewer_export)
    assert "gold" not in str(reviewer_export)

    assert items[0]["claim"] == "Compound X reduces inflammation."
    assert items[0]["citations"][0]["text"] == (
        "Compound X reduced inflammation."
    )


def test_review_package_generates_unique_ids_for_every_claim():
    package = build_human_review_package(
        make_records(),
        review_id_factory=iter(
            ["rv_unique_1", "rv_unique_2"]
        ).__next__,
    )

    items = package["reviewer_export"]["review_items"]
    review_ids = [item["review_id"] for item in items]

    assert len(review_ids) == len(set(review_ids))
    assert all(review_id not in {"101", "202"} for review_id in review_ids)


def test_review_package_rejects_duplicate_generated_ids():
    with pytest.raises(ValueError, match="duplicate|unique"):
        build_human_review_package(
            make_records(),
            review_id_factory=lambda: "rv_duplicate",
        )


def test_review_package_rejects_empty_generated_id():
    with pytest.raises(ValueError, match="review_id"):
        build_human_review_package(
            make_records(),
            review_id_factory=lambda: "",
        )


def test_review_package_rejects_tampered_evidence_provenance():
    records = make_records()
    records[0]["selected_evidence"][0]["sentences"][0]["text"] = (
        "Tampered evidence sentence."
    )

    with pytest.raises(ValueError, match="does not match ordered evidence"):
        build_human_review_package(records)
