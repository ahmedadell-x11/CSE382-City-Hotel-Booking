"""Regression artifact contract checks; no model fitting or test access."""

import hashlib
import json
from pathlib import Path

from src.app.input_validation import EXPECTED_FEATURES
from scripts.export_regression_contract import digest
from src.utils.config import PROJECT_ROOT


REQUIRED_KEYS = {
    "task", "model_name", "target", "representation",
    "feature_columns", "schema_version", "random_state",
    "split_hash", "best_params", "validation_metrics",
    "test_metrics", "class_labels", "decision_threshold",
    "library_versions", "training_commit", "artifact_sha256",
}


def test_exported_regression_metadata_contract():
    root = PROJECT_ROOT
    path = root / "artifacts/regression/metadata.json"

    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    selection = json.loads(
        (root / "outputs/regression/selection.json").read_text(
            encoding="utf-8-sig"
        )
    )
    result = json.loads(
        (root / "outputs/regression/final_test_evaluation.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert set(metadata) == REQUIRED_KEYS
    assert metadata["task"] == "regression"
    assert metadata["target"] == "ADR"
    assert metadata["model_name"] == selection["selected"]["model"]
    assert metadata["representation"] == selection["selected"]["representation"]
    assert metadata["best_params"] == selection["selected"]["params"]
    assert metadata["test_metrics"] == result["metrics"]
    assert metadata["split_hash"] == result["split_hash"]
    assert metadata["feature_columns"] == list(EXPECTED_FEATURES)
    assert metadata["schema_version"] == 1
    assert metadata["random_state"] == 42
    assert metadata["class_labels"] is None
    assert metadata["decision_threshold"] is None
    assert len(metadata["artifact_sha256"]) == 64
    assert len(metadata["training_commit"]) == 40
    assert "python" in metadata["library_versions"]

    # CI does not need a 580 MB fitted model.
    # When available locally, also verify its exact bytes.
    artifact = root / "artifacts/regression/best_pipeline.joblib"
    if artifact.is_file():
        assert digest(artifact) == metadata["artifact_sha256"]


def test_artifact_digest_detects_tampering(tmp_path):
    path = tmp_path / "synthetic.joblib"
    original = b"synthetic artifact content"
    path.write_bytes(original)

    expected = hashlib.sha256(original).hexdigest()
    assert digest(path) == expected

    path.write_bytes(original + b"tampered")
    assert digest(path) != expected
