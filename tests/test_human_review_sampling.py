
import pytest

from hs.human_review_sampling import (
    select_stratified_human_review_sample,
)


def make_population():
    golds = []
    records = []
    claim_id = 1

    for label, count in (
        ("SUPPORT", 124),
        ("CONTRADICT", 64),
        ("NEI", 112),
    ):
        for index in range(count):
            evidence = {}
            if label != "NEI":
                evidence = {
                    f"DOC-{claim_id}": [
                        {
                            "label": label,
                            "sentences": [0],
                        }
                    ]
                }

            golds.append({
                "id": claim_id,
                "claim": f"Claim {claim_id}",
                "evidence": evidence,
            })

            records.append({
                "claim_id": claim_id,
                "status": "completed",
                "prediction": {},
            })

            claim_id += 1

    return golds, records


def test_selects_proportional_60_claim_sample():
    golds, records = make_population()

    result = select_stratified_human_review_sample(
        golds,
        records,
        sample_size=60,
        seed=41515,
    )

    manifest = result["sampling_manifest"]

    assert len(result["records"]) == 60
    assert manifest["population_by_verdict"] == {
        "SUPPORT": 124,
        "CONTRADICT": 64,
        "NEI": 112,
    }
    assert manifest["sampled_by_verdict"] == {
        "SUPPORT": 25,
        "CONTRADICT": 13,
        "NEI": 22,
    }
    assert manifest["seed"] == 41515


def test_sampling_is_deterministic_for_same_seed():
    golds, records = make_population()

    first = select_stratified_human_review_sample(
        golds, records, sample_size=60, seed=41515
    )
    second = select_stratified_human_review_sample(
        golds, records, sample_size=60, seed=41515
    )

    assert (
        first["sampling_manifest"]["selected_claim_ids"]
        == second["sampling_manifest"]["selected_claim_ids"]
    )


def test_sampling_excludes_failed_and_missing_claims():
    golds = [
        {"id": 1, "evidence": {
            "d1": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "evidence": {
            "d2": [{"label": "CONTRADICT", "sentences": [0]}]}},
        {"id": 3, "evidence": {}},
    ]
    records = [
        {"claim_id": 1, "status": "completed"},
        {"claim_id": 2, "status": "error"},
    ]

    result = select_stratified_human_review_sample(
        golds, records, sample_size=1, seed=10
    )

    manifest = result["sampling_manifest"]

    assert manifest["eligible_completed_claims"] == 1
    assert manifest["error_claims"] == 1
    assert manifest["missing_claims"] == 1
    assert manifest["selected_claim_ids"] == [1]


def test_rejects_sample_larger_than_completed_population():
    golds, records = make_population()

    with pytest.raises(ValueError, match="sample_size"):
        select_stratified_human_review_sample(
            golds, records, sample_size=301, seed=1
        )


def test_rejects_duplicate_gold_claim_ids():
    golds = [
        {"id": 1, "evidence": {}},
        {"id": 1, "evidence": {}},
    ]

    with pytest.raises(ValueError, match="duplicate"):
        select_stratified_human_review_sample(
            golds, [], sample_size=1, seed=1
        )


def test_rejects_duplicate_record_claim_ids():
    golds = [{"id": 1, "evidence": {}}]
    records = [
        {"claim_id": 1, "status": "completed"},
        {"claim_id": 1, "status": "error"},
    ]

    with pytest.raises(ValueError, match="duplicate"):
        select_stratified_human_review_sample(
            golds, records, sample_size=1, seed=1
        )


def test_rejects_unknown_record_claim_id():
    golds = [{"id": 1, "evidence": {}}]
    records = [{"claim_id": 2, "status": "completed"}]

    with pytest.raises(ValueError, match="unknown"):
        select_stratified_human_review_sample(
            golds, records, sample_size=1, seed=1
        )


def test_rejects_conflicting_gold_verdicts():
    golds = [{
        "id": 1,
        "evidence": {
            "d1": [{"label": "SUPPORT", "sentences": [0]}],
            "d2": [{"label": "CONTRADICT", "sentences": [0]}],
        },
    }]

    records = [{"claim_id": 1, "status": "completed"}]

    with pytest.raises(ValueError, match="conflicting"):
        select_stratified_human_review_sample(
            golds, records, sample_size=1, seed=1
        )


@pytest.mark.parametrize("sample_size", [0, -1, True, 1.5])
def test_rejects_invalid_sample_size(sample_size):
    with pytest.raises(ValueError, match="sample_size"):
        select_stratified_human_review_sample(
            [{"id": 1, "evidence": {}}],
            [{"claim_id": 1, "status": "completed"}],
            sample_size=sample_size,
            seed=1,
        )


@pytest.mark.parametrize("seed", [True, 1.5, "41515"])
def test_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        select_stratified_human_review_sample(
            [{"id": 1, "evidence": {}}],
            [{"claim_id": 1, "status": "completed"}],
            sample_size=1,
            seed=seed,
        )
