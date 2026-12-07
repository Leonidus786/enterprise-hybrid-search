
import json

import pytest

from hs.human_review import write_human_review_package


def make_package():
    return {
        "reviewer_export": {
            "schema_version": 1,
            "review_items": [
                {
                    "review_id": "rv_a81f3c",
                    "claim": "Compound X reduces inflammation.",
                    "citations": [
                        {
                            "citation_id": "C1",
                            "text": "Compound X reduced inflammation.",
                        }
                    ],
                }
            ],
        },
        "private_mapping": {
            "schema_version": 1,
            "review_id_to_claim_id": {
                "rv_a81f3c": 101,
            },
        },
    }


def test_writes_reviewer_export_and_private_mapping_separately(tmp_path):
    reviewer_dir = tmp_path / "reviewer"
    private_dir = tmp_path / "private"

    reviewer_dir.mkdir()
    private_dir.mkdir()

    reviewer_path = reviewer_dir / "review_export.json"
    private_path = private_dir / "review_mapping.json"

    result = write_human_review_package(
        make_package(),
        reviewer_export_path=reviewer_path,
        private_mapping_path=private_path,
    )

    assert reviewer_path.is_file()
    assert private_path.is_file()

    assert result["reviewer_export_path"] == str(reviewer_path.resolve())
    assert result["private_mapping_path"] == str(private_path.resolve())

    reviewer_data = json.loads(reviewer_path.read_text(encoding="utf-8"))
    private_data = json.loads(private_path.read_text(encoding="utf-8"))

    assert reviewer_data == make_package()["reviewer_export"]
    assert private_data == make_package()["private_mapping"]

    assert "claim_id" not in reviewer_path.read_text(encoding="utf-8")
    assert "claim_id" in private_path.read_text(encoding="utf-8")


def test_rejects_same_directory_for_public_and_private_files(tmp_path):
    with pytest.raises(ValueError, match="separate directories"):
        write_human_review_package(
            make_package(),
            reviewer_export_path=tmp_path / "review.json",
            private_mapping_path=tmp_path / "mapping.json",
        )


def test_rejects_nested_private_directory_inside_public_directory(tmp_path):
    reviewer_dir = tmp_path / "public"
    private_dir = reviewer_dir / "private"

    reviewer_dir.mkdir()
    private_dir.mkdir()

    with pytest.raises(ValueError, match="separate directories"):
        write_human_review_package(
            make_package(),
            reviewer_export_path=reviewer_dir / "review.json",
            private_mapping_path=private_dir / "mapping.json",
        )


def test_refuses_to_overwrite_existing_output(tmp_path):
    reviewer_dir = tmp_path / "reviewer"
    private_dir = tmp_path / "private"

    reviewer_dir.mkdir()
    private_dir.mkdir()

    reviewer_path = reviewer_dir / "review.json"
    private_path = private_dir / "mapping.json"

    reviewer_path.write_text("EXISTING DATA", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_human_review_package(
            make_package(),
            reviewer_export_path=reviewer_path,
            private_mapping_path=private_path,
        )

    assert reviewer_path.read_text(encoding="utf-8") == "EXISTING DATA"
    assert not private_path.exists()


def test_rejects_mismatched_review_ids_in_private_mapping(tmp_path):
    package = make_package()
    package["private_mapping"]["review_id_to_claim_id"] = {
        "rv_different": 101,
    }

    (tmp_path / "reviewer").mkdir()
    (tmp_path / "private").mkdir()

    with pytest.raises(ValueError, match="mapping"):
        write_human_review_package(
            package,
            reviewer_export_path=tmp_path / "reviewer" / "review.json",
            private_mapping_path=tmp_path / "private" / "mapping.json",
        )


def test_rejects_sensitive_fields_in_public_export(tmp_path):
    package = make_package()
    package["reviewer_export"]["review_items"][0]["predicted_verdict"] = (
        "SUPPORT"
    )

    (tmp_path / "reviewer").mkdir()
    (tmp_path / "private").mkdir()

    with pytest.raises(ValueError, match="blinding"):
        write_human_review_package(
            package,
            reviewer_export_path=tmp_path / "reviewer" / "review.json",
            private_mapping_path=tmp_path / "private" / "mapping.json",
        )
