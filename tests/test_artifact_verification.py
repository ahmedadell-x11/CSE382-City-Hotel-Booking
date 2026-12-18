import hashlib
import json

import pytest

from src.app.artifact_verification import verify_artifact


def test_valid_artifact(tmp_path):
    model = tmp_path / "model.joblib"
    metadata = tmp_path / "metadata.json"

    model.write_bytes(b"test model")

    metadata.write_text(json.dumps({
        "task": "regression",
        "artifact_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }), encoding="utf-8")

    result = verify_artifact(model, metadata, "regression")

    assert result["task"] == "regression"


def test_wrong_task(tmp_path):
    model = tmp_path / "model.joblib"
    metadata = tmp_path / "metadata.json"

    model.write_bytes(b"test model")
    metadata.write_text(
        json.dumps({"task": "classification"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="task mismatch"):
        verify_artifact(model, metadata, "regression")


def test_missing_checksum(tmp_path):
    model = tmp_path / "model.joblib"
    metadata = tmp_path / "metadata.json"

    model.write_bytes(b"test model")
    metadata.write_text(
        json.dumps({"task": "regression"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum"):
        verify_artifact(model, metadata, "regression")