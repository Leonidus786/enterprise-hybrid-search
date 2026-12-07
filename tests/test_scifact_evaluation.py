"""Tests for SciFact-compatible evidence scoring and project verdict metrics."""

from __future__ import annotations

import pytest

from hs.scifact_evaluation import SciFactEvaluator, evaluate_claim_verdicts


GOLDS = [
    {
        "id": 1,
        "claim": "Claim one",
        "evidence": {
            "d1": [
                {"sentences": [0, 1], "label": "SUPPORT"},
                {"sentences": [3], "label": "SUPPORT"},
            ],
            "d2": [{"sentences": [2], "label": "SUPPORT"}],
        },
        "cited_doc_ids": ["d1", "d2"],
    },
    {
        "id": 2,
        "claim": "Claim two",
        "evidence": {
            "d3": [{"sentences": [0, 2], "label": "CONTRADICT"}],
        },
        "cited_doc_ids": ["d3"],
    },
    {
        "id": 3,
        "claim": "Claim three",
        "evidence": {},
        "cited_doc_ids": ["d4"],
    },
]


PREDICTIONS = [
    {
        "id": 1,
        "evidence": {
            # Abstract scoring sees only the first three indices, while
            # sentence scoring sees all four and requires complete rationale sets.
            "d1": {"sentences": [0, 1, 2, 3], "label": "SUPPORT"},
            "d2": {"sentences": [2], "label": "SUPPORT"},
            "d_extra": {"sentences": [8], "label": "SUPPORT"},
        },
    },
    {
        "id": 2,
        "evidence": {
            # Correct sentences with the wrong label: selection gets credit,
            # selection-plus-label and abstract label scoring do not.
            "d3": {"sentences": [0, 2], "label": "SUPPORT"},
        },
    },
    {
        "id": 3,
        "evidence": {
            # NEI gold with a predicted evidence document is a false positive.
            "d_false_positive": {"sentences": [1], "label": "SUPPORT"},
        },
    },
]


def test_official_scipfact_metrics_match_reference_counts() -> None:
    metrics = SciFactEvaluator(verbose=True).evaluate(GOLDS, PREDICTIONS)

    assert metrics == pytest.approx(
        {
            "abstract_label_only_precision": 2 / 5,
            "abstract_label_only_recall": 2 / 3,
            "abstract_label_only_f1": 0.5,
            "abstract_rationalized_precision": 2 / 5,
            "abstract_rationalized_recall": 2 / 3,
            "abstract_rationalized_f1": 0.5,
            "sentence_selection_precision": 6 / 9,
            "sentence_selection_recall": 6 / 6,
            "sentence_selection_f1": 0.8,
            "sentence_label_precision": 4 / 9,
            "sentence_label_recall": 4 / 6,
            "sentence_label_f1": 8 / 15,
        }
    )


def test_default_scipfact_metrics_return_only_f1_values() -> None:
    metrics = SciFactEvaluator().evaluate(GOLDS, PREDICTIONS)

    assert metrics == pytest.approx(
        {
            "abstract_label_only_f1": 0.5,
            "abstract_rationalized_f1": 0.5,
            "sentence_selection_f1": 0.8,
            "sentence_label_f1": 8 / 15,
        }
    )


def test_abstract_rationalization_uses_at_least_three_or_shortest_gold_length() -> None:
    golds = [
        {
            "id": 10,
            "evidence": {
                "doc": [{"sentences": [0, 1, 2, 3], "label": "SUPPORT"}],
            },
        }
    ]
    predictions = [
        {
            "id": 10,
            "evidence": {
                "doc": {"sentences": [0, 1, 2, 3], "label": "SUPPORT"},
            },
        }
    ]

    metrics = SciFactEvaluator(verbose=True).evaluate(golds, predictions)

    assert metrics["abstract_rationalized_f1"] == 1.0
    assert metrics["sentence_selection_f1"] == 1.0


def test_sentence_selection_requires_the_entire_gold_rationale_set() -> None:
    golds = [
        {
            "id": 11,
            "evidence": {
                "doc": [{"sentences": [0, 1], "label": "SUPPORT"}],
            },
        }
    ]
    predictions = [
        {"id": 11, "evidence": {"doc": {"sentences": [0], "label": "SUPPORT"}}}
    ]

    metrics = SciFactEvaluator(verbose=True).evaluate(golds, predictions)

    assert metrics["abstract_label_only_f1"] == 1.0
    assert metrics["abstract_rationalized_f1"] == 0.0
    assert metrics["sentence_selection_f1"] == 0.0
    assert metrics["sentence_label_f1"] == 0.0


def test_nei_with_empty_prediction_evidence_is_valid_and_scores_zero_evidence() -> None:
    golds = [{"id": 12, "evidence": {}}]
    predictions = [{"id": 12, "evidence": {}}]

    metrics = SciFactEvaluator(verbose=True).evaluate(golds, predictions)

    assert set(metrics) == {
        "abstract_label_only_precision",
        "abstract_label_only_recall",
        "abstract_label_only_f1",
        "abstract_rationalized_precision",
        "abstract_rationalized_recall",
        "abstract_rationalized_f1",
        "sentence_selection_precision",
        "sentence_selection_recall",
        "sentence_selection_f1",
        "sentence_label_precision",
        "sentence_label_recall",
        "sentence_label_f1",
    }
    assert all(value == 0.0 for value in metrics.values())


def test_scipfact_scorer_rejects_claim_order_mismatch() -> None:
    predictions = [PREDICTIONS[1], PREDICTIONS[0], PREDICTIONS[2]]

    with pytest.raises(ValueError, match="order|match|claim"):
        SciFactEvaluator().evaluate(GOLDS, predictions)


def test_scipfact_scorer_rejects_prediction_labels_outside_official_schema() -> None:
    predictions = [
        {"id": 1, "evidence": {"d1": {"sentences": [0], "label": "NEI"}}},
        PREDICTIONS[1],
        PREDICTIONS[2],
    ]

    with pytest.raises(ValueError, match="label|SUPPORT|CONTRADICT"):
        SciFactEvaluator().evaluate(GOLDS, predictions)


def test_scipfact_scorer_rejects_overlapping_gold_rationale_sets() -> None:
    golds = [
        {
            "id": 13,
            "evidence": {
                "doc": [
                    {"sentences": [0, 1], "label": "SUPPORT"},
                    {"sentences": [1, 2], "label": "SUPPORT"},
                ],
            },
        }
    ]
    predictions = [
        {"id": 13, "evidence": {
            "doc": {"sentences": [0, 1, 2], "label": "SUPPORT"}}}
    ]

    with pytest.raises(ValueError, match="overlap|rationale|sentence"):
        SciFactEvaluator().evaluate(golds, predictions)


def test_claim_verdict_metrics_cover_support_contradict_and_nei() -> None:
    golds = [
        {"id": 1, "evidence": {"a": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "evidence": {"b": [{"label": "SUPPORT", "sentences": [1]}]}},
        {"id": 3, "evidence": {
            "c": [{"label": "CONTRADICT", "sentences": [2]}]}},
        {"id": 4, "evidence": {}},
    ]
    predictions = [
        {"id": 1, "evidence": {"a": {"label": "SUPPORT", "sentences": [0]}}},
        {"id": 2, "evidence": {
            "b": {"label": "CONTRADICT", "sentences": [1]}}},
        {"id": 3, "evidence": {"c": {"label": "SUPPORT", "sentences": [2]}}},
        {"id": 4, "evidence": {}},
    ]

    metrics = evaluate_claim_verdicts(golds, predictions)

    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["per_class"]["SUPPORT"]["f1"] == 0.5
    assert metrics["per_class"]["CONTRADICT"]["f1"] == 0.0
    assert metrics["per_class"]["NEI"]["f1"] == 1.0
    assert metrics["confusion_matrix"]["SUPPORT"] == {
        "SUPPORT": 1,
        "CONTRADICT": 1,
        "NEI": 0,
    }


def test_claim_verdict_metrics_reject_conflicting_predicted_document_labels() -> None:
    golds = [{"id": 1, "evidence": {"a": [{"label": "SUPPORT", "sentences": [0]}]}}]
    predictions = [
        {
            "id": 1,
            "evidence": {
                "a": {"label": "SUPPORT", "sentences": [0]},
                "b": {"label": "CONTRADICT", "sentences": [1]},
            },
        }
    ]

    with pytest.raises(ValueError, match="conflicting|single|verdict"):
        evaluate_claim_verdicts(golds, predictions)


def test_claim_verdict_metrics_reject_claim_order_mismatch() -> None:
    golds = [{"id": 1, "evidence": {}}, {"id": 2, "evidence": {}}]
    predictions = [{"id": 2, "evidence": {}}, {"id": 1, "evidence": {}}]

    with pytest.raises(ValueError, match="order|match|claim"):
        evaluate_claim_verdicts(golds, predictions)


@pytest.mark.parametrize(
    (
        "gold_evidence",
        "predicted_evidence",
        "expected_precision",
        "expected_recall",
        "expected_f1",
    ),
    [
        pytest.param({}, {}, None, None, None, id="both-empty"),
        pytest.param(
            {"10": [{"label": "SUPPORT", "sentences": [0]}]},
            {},
            None,
            0.0,
            0.0,
            id="no-predicted-citations",
        ),
        pytest.param(
            {},
            {"10": {"label": "SUPPORT", "sentences": [0]}},
            0.0,
            None,
            0.0,
            id="no-gold-citations",
        ),
    ],
)
def test_citation_support_undefined_denominators(
    gold_evidence,
    predicted_evidence,
    expected_precision,
    expected_recall,
    expected_f1,
):
    from hs.scifact_evaluation import evaluate_citation_support

    metrics = evaluate_citation_support(
        [{"id": 901, "evidence": gold_evidence}],
        [{"id": 901, "evidence": predicted_evidence}],
    )

    assert metrics["precision"] == expected_precision
    assert metrics["recall"] == expected_recall
    assert metrics["f1"] == expected_f1
