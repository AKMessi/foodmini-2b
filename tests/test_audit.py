from __future__ import annotations

from conftest import record_dict
from PIL import Image

from foodmini.data.audit import audit_records
from foodmini.data.models import ExampleRecord


def test_exact_duplicate_detection() -> None:
    records = [
        ExampleRecord.from_dict(record_dict(example_id="a")),
        ExampleRecord.from_dict(record_dict(example_id="b")),
    ]
    report = audit_records(records)
    assert any(issue.code == "exact_duplicate" for issue in report.issues)
    assert not report.has_critical


def test_split_leakage_is_critical() -> None:
    records = [
        ExampleRecord.from_dict(record_dict(example_id="train", role="train")),
        ExampleRecord.from_dict(record_dict(example_id="test", role="test")),
    ]
    report = audit_records(records)
    assert any(issue.code == "exact_checksum_leakage" for issue in report.issues)
    assert report.has_critical


def test_missing_local_image_is_critical(tmp_path) -> None:
    record = ExampleRecord.from_dict(record_dict(local_image_path=str(tmp_path / "absent.jpg")))
    assert any(issue.code == "missing_image" for issue in audit_records([record]).issues)


def test_perceptual_split_leakage_is_critical(tmp_path) -> None:
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    Image.new("RGB", (16, 16), "red").save(first_path)
    Image.new("RGB", (32, 32), "red").save(second_path)
    records = [
        ExampleRecord.from_dict(
            record_dict(
                example_id="train",
                sha256="1" * 64,
                local_image_path=str(first_path),
                role="train",
            )
        ),
        ExampleRecord.from_dict(
            record_dict(
                example_id="test",
                sha256="2" * 64,
                local_image_path=str(second_path),
                role="test",
            )
        ),
    ]
    assert any(issue.code == "perceptual_leakage" for issue in audit_records(records).issues)


def test_unknown_licence_is_critical() -> None:
    record = ExampleRecord.from_dict(record_dict(licence="unknown"))
    assert any(issue.code == "invalid_licence" for issue in audit_records([record]).issues)
