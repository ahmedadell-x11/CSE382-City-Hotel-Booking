"""Export the existing verified regression model to the handbook contract.

This script never fits a model or evaluates the held-out test.
"""
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

from src.app.input_validation import EXPECTED_FEATURES
from src.regression.finalization import (
    verify_frozen_selection,
    verify_regression_evidence_manifest,
    regression_artifact_sha256,
)
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    config = load_config_for_tasks(
        ["regression", "dimensionality_reduction"]
    )

    verify_frozen_selection(config)
    verify_regression_evidence_manifest(config)

    root = PROJECT_ROOT
    selection = load_json(root / "outputs/regression/selection.json")
    result = load_json(root / "outputs/regression/final_test_evaluation.json")

    selected = selection["selected"]

    if result["status"] != "completed":
        raise ValueError("Official final evaluation is incomplete.")

    for field, expected in [
        ("model", selected["model"]),
        ("configuration", selected["configuration"]),
        ("representation", selected["representation"]),
    ]:
        if result[field] != expected:
            raise ValueError(f"Final result differs from selection: {field}")

    if result["test_evaluated"] is not True:
        raise ValueError("Missing official test evaluation record.")

    with (root / "outputs/regression/results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        records = list(csv.DictReader(stream))

    matches = [
        record for record in records
        if record["model"] == selected["model"]
        and record["configuration"] == selected["configuration"]
        and record["representation"] == selected["representation"]
        and record["evaluation_split"] == "validation"
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one matching validation record, found {len(matches)}"
        )

    validation_metrics = json.loads(matches[0]["metrics"])
    test_metrics = result["metrics"]

    required_metrics = {"mae", "mse", "rmse", "r2"}

    if set(validation_metrics) != required_metrics:
        raise ValueError("Unexpected validation metrics schema.")

    if set(test_metrics) != required_metrics:
        raise ValueError("Unexpected test metrics schema.")

    artifact_dir = root / "artifacts/regression"
    legacy_path = artifact_dir / "final_pipeline.joblib"
    destination = artifact_dir / "best_pipeline.joblib"
    metadata_path = artifact_dir / "metadata.json"

    if not legacy_path.is_file():
        raise FileNotFoundError(legacy_path)

    if destination.exists() or metadata_path.exists():
        raise FileExistsError(
            "Contract artifact or metadata already exists; refusing overwrite."
        )

    # The final evaluation record identifies the original artifact.
    if result["artifact"] != "artifacts/regression/final_pipeline.joblib":
        raise ValueError("Unexpected original evaluated artifact path.")

    # This commit records the original final-evaluation evidence.
    # It is source provenance, not an independently recorded fit timestamp.
    provenance_commit = subprocess.check_output(
        [
            "git", "log", "-1", "--format=%H", "--",
            "outputs/regression/final_test_evaluation.json"
        ],
        cwd=root,
        text=True,
    ).strip()

    if len(provenance_commit) != 40:
        raise ValueError("Unable to establish Git source provenance.")

    versions = {"python": platform.python_version()}

    for package in (
        "numpy", "pandas", "scipy", "scikit-learn",
        "joblib", "PyYAML"
    ):
        versions[package] = importlib.metadata.version(package)

    checksum_path = legacy_path.with_suffix(".sha256")
    expected_hash = checksum_path.read_text(encoding="utf-8").strip()

    original_hash = regression_artifact_sha256(legacy_path)

    if original_hash != expected_hash:
        raise ValueError("Regression artifact checksum mismatch.")

    try:
        # Exclusive creation prevents accidental replacement.
        with legacy_path.open("rb") as source:
            with destination.open("xb") as target:
                shutil.copyfileobj(source, target, 8 * 1024 * 1024)

        copied_hash = digest(destination)

        if copied_hash != original_hash:
            raise ValueError("Copied model checksum differs from original.")

        metadata = {
            "task": "regression",
            "model_name": selected["model"],
            "target": "ADR",
            "representation": selected["representation"],
            "feature_columns": list(EXPECTED_FEATURES),
            "schema_version": 1,
            "random_state": 42,
            "split_hash": result["split_hash"],
            "best_params": selected["params"],
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "class_labels": None,
            "decision_threshold": None,
            "library_versions": versions,
            "training_commit": provenance_commit,
            "artifact_sha256": copied_hash,
        }

        with metadata_path.open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(
                metadata, stream, indent=2,
                sort_keys=True, allow_nan=False
            )
            stream.write("\n")

    except Exception:
        # Only delete the new, incomplete export.
        destination.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise

    print("PASS: Existing fitted model preserved")
    print("PASS: Contract model exported without retraining")
    print("PASS: Original and exported SHA-256 hashes agree")
    print("PASS: Handbook metadata generated")
    print("Source provenance commit:", provenance_commit)
    print("Exported artifact:", destination)
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
