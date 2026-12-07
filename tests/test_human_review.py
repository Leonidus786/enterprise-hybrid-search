
import pytest

from hs.human_review import build_human_review_items, evaluate_human_review


def make_records():
    return [
        {
            "claim_id": 1,
            "claim": "Compound X reduces inflammation.",
            "status": "completed",
            "prediction": {
                "10": {"label": "SUPPORT", "sentences": [0, 2]}
            },
            "selected_evidence": [
                {
                    "evidence_id": "E1",
                    "doc_id": "10",
                    "title": "Study 10",
                    "source": "Journal A",
                    "sentences": [
                        {"index": 0, "text": "Compound X reduced inflammation."},
                        {"index": 1, "text": "The study included 100 participants."},
                        {"index": 2, "text": "The effect was statistically significant."},
                    ],
                }
            ],
        },
        {
            "claim_id": 2,
            "claim": "Compound Y increases blood pressure.",
            "status": "completed",
            "prediction": {
                "20": {"label": "CONTRADICT", "sentences": [1]}
            },
            "selected_evidence": [
                {
                    "evidence_id": "E2",
                    "doc_id": "20",
                    "title": "Study 20",
                    "source": "Journal B",
                    "sentences": [
                        {"index": 0, "text": "Participants were monitored."},
                        {"index": 1, "text": "Compound Y did not increase blood pressure."},
                    ],
                }
            ],
        },
        {
            "claim_id": 3,
            "claim": "Claim with insufficient evidence.",
            "status": "completed",
            "prediction": {},
            "selected_evidence": [],
        },
        {
            "claim_id": 4,
            "claim": "Failed claim.",
            "status": "error",
            "error_type": "LLMTimeoutError",
            "error": "Provider timed out.",
        },
    ]


def make_annotations():
    return [
        {
            "claim_id": 1,
            "human_verdict": "SUPPORT",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "SUPPORTS_CLAIM"},
                {"citation_id": "C2", "judgment": "IRRELEVANT"},
            ],
        },
        {
            "claim_id": 2,
            "human_verdict": "CONTRADICT",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "CONTRADICTS_CLAIM"}
            ],
        },
        {
            "claim_id": 3,
            "human_verdict": "NEI",
            "citation_judgments": [],
        },
    ]


def test_review_export_is_blinded_and_contains_only_predicted_citations():
    result = build_human_review_items(make_records())

    assert result["schema_version"] == 1
    items = result["review_items"]

    assert [item["claim_id"] for item in items] == [1, 2, 3]

    first = items[0]
    assert first["claim"] == "Compound X reduces inflammation."
    assert [item["citation_id"] for item in first["citations"]] == ["C1", "C2"]
    assert [item["sentence_index"] for item in first["citations"]] == [0, 2]
    assert [item["text"] for item in first["citations"]] == [
        "Compound X reduced inflammation.",
        "The effect was statistically significant.",
    ]

    # The exported review must not reveal predicted labels or gold labels.
    assert "prediction" not in first
    assert "predicted_label" not in first
    assert "gold" not in first
    assert "evidence" not in first


def test_review_export_skips_failed_claims_and_keeps_nei_claims():
    result = build_human_review_items(make_records())

    claim_ids = [item["claim_id"] for item in result["review_items"]]

    assert claim_ids == [1, 2, 3]
    nei_item = result["review_items"][2]
    assert nei_item["citations"] == []


def test_human_review_reports_verdict_and_citation_metrics():
    metrics = evaluate_human_review(make_records(), make_annotations())

    assert metrics["coverage"] == {
        "eligible_claims": 3,
        "reviewed_claims": 3,
        "unreviewed_claims": 0,
        "review_coverage": 1.0,
    }

    assert metrics["verdict"] == {
        "evaluated_claims": 3,
        "uncertain_claims": 0,
        "correct": 3,
        "agreement": 1.0,
    }

    assert metrics["citations"] == {
        "total": 3,
        "judged": 3,
        "faithful": 2,
        "relevant": 2,
        "unsupported": 1,
        "faithfulness_precision": pytest.approx(2 / 3),
        "relevance_precision": pytest.approx(2 / 3),
    }


def test_unreviewed_claims_are_explicitly_counted():
    annotations = make_annotations()[:1]

    metrics = evaluate_human_review(make_records(), annotations)

    assert metrics["coverage"]["eligible_claims"] == 3
    assert metrics["coverage"]["reviewed_claims"] == 1
    assert metrics["coverage"]["unreviewed_claims"] == 2
    assert metrics["coverage"]["review_coverage"] == pytest.approx(1 / 3)


def test_uncertain_verdict_is_excluded_from_verdict_agreement():
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": "UNCERTAIN",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "SUPPORTS_CLAIM"},
                {"citation_id": "C2", "judgment": "IRRELEVANT"},
            ],
        }
    ]

    metrics = evaluate_human_review(make_records(), annotations)

    assert metrics["verdict"]["evaluated_claims"] == 0
    assert metrics["verdict"]["uncertain_claims"] == 1
    assert metrics["verdict"]["agreement"] is None

    # Citation-level judgments remain usable.
    assert metrics["citations"]["judged"] == 2


def test_opposite_evidence_direction_is_relevant_but_not_faithful():
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": "CONTRADICT",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "CONTRADICTS_CLAIM"},
                {"citation_id": "C2", "judgment": "INSUFFICIENT"},
            ],
        }
    ]

    metrics = evaluate_human_review(make_records(), annotations)

    assert metrics["verdict"]["correct"] == 0
    assert metrics["citations"]["relevant"] == 1
    assert metrics["citations"]["faithful"] == 0
    assert metrics["citations"]["unsupported"] == 1
    assert metrics["citations"]["faithfulness_precision"] == 0.0


def test_missing_citation_judgment_is_rejected():
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": "SUPPORT",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "SUPPORTS_CLAIM"}
            ],
        }
    ]

    with pytest.raises(ValueError, match="citation"):
        evaluate_human_review(make_records(), annotations)


def test_unknown_citation_id_is_rejected():
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": "SUPPORT",
            "citation_judgments": [
                {"citation_id": "C99", "judgment": "SUPPORTS_CLAIM"},
                {"citation_id": "C2", "judgment": "IRRELEVANT"},
            ],
        }
    ]

    with pytest.raises(ValueError, match="citation"):
        evaluate_human_review(make_records(), annotations)


def test_duplicate_claim_annotations_are_rejected():
    annotations = make_annotations()
    annotations.append(dict(annotations[0]))

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_human_review(make_records(), annotations)


@pytest.mark.parametrize("verdict", ["UNKNOWN", "support", None, True])
def test_invalid_human_verdict_is_rejected(verdict):
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": verdict,
            "citation_judgments": [
                {"citation_id": "C1", "judgment": "SUPPORTS_CLAIM"},
                {"citation_id": "C2", "judgment": "IRRELEVANT"},
            ],
        }
    ]

    with pytest.raises((TypeError, ValueError)):
        evaluate_human_review(make_records(), annotations)


@pytest.mark.parametrize(
    "judgment",
    ["SUPPORT", "CONTRADICT", "UNKNOWN", None, True],
)
def test_invalid_citation_judgment_is_rejected(judgment):
    annotations = [
        {
            "claim_id": 1,
            "human_verdict": "SUPPORT",
            "citation_judgments": [
                {"citation_id": "C1", "judgment": judgment},
                {"citation_id": "C2", "judgment": "IRRELEVANT"},
            ],
        }
    ]

    with pytest.raises((TypeError, ValueError)):
        evaluate_human_review(make_records(), annotations)


def test_annotation_for_failed_claim_is_rejected():
    annotations = [
        {
            "claim_id": 4,
            "human_verdict": "NEI",
            "citation_judgments": [],
        }
    ]

    with pytest.raises(ValueError, match="claim"):
        evaluate_human_review(make_records(), annotations)


def test_claim_with_no_citations_has_undefined_citation_precision():
    metrics = evaluate_human_review(
        make_records(),
        [
            {
                "claim_id": 3,
                "human_verdict": "NEI",
                "citation_judgments": [],
            }
        ],
    )

    assert metrics["citations"]["total"] == 0
    assert metrics["citations"]["judged"] == 0
    assert metrics["citations"]["faithfulness_precision"] is None
    assert metrics["citations"]["relevance_precision"] is None
