import pytest

from app.data.ingestion import inspect_frame, read_csv_bytes


def test_csv_upload_reports_real_schema_and_missing_values():
    payload = b"age,target,chol\n54,1,220\n61,0,\n"
    frame, dataset_id = read_csv_bytes(payload)
    summary = inspect_frame(frame)

    assert dataset_id
    assert summary["rows"] == 2
    assert summary["columns"] == ["age", "target", "chol"]
    assert summary["target_candidates"] == ["target"]
    assert summary["missing_values"]["chol"] == 1


def test_csv_rejects_duplicate_column_names():
    with pytest.raises(ValueError, match="unique"):
        read_csv_bytes(b"age,age\n54,55\n")


def test_csv_rejects_empty_content():
    with pytest.raises(ValueError, match="non-empty"):
        read_csv_bytes(b"")
