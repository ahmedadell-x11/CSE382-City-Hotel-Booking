"""Tests for safe reconstruction of a selected regression pipeline."""

from copy import deepcopy

import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.regression.finalization import build_selected_pipeline
from src.utils.config import load_config_for_tasks


@pytest.fixture
def config():
    return load_config_for_tasks([
        "regression",
        "dimensionality_reduction",
    ])


@pytest.fixture
def selection(config):
    from src.evaluation.comparison import _read_task_results

    rows = _read_task_results("regression", config)

    matching = [
        row for row in rows
        if row["model"] == "random_forest"
        and row["configuration"] == "tuned"
        and row["representation"] == "original"
        and row["evaluation_split"] == "validation"
    ]

    assert len(matching) == 1

    return {
        "task": "regression",
        "criterion": "mae",
        "selected": {
            "model": "random_forest",
            "configuration": "tuned",
            "representation": "original",
            "params": deepcopy(matching[0]["parameters"]),
        },
        "test_evaluated": False,
    }


def test_selected_pipeline_reconstructs_without_fit(
    selection, config, monkeypatch
):
    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Reconstruction must not fit models.")

    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)

    pipeline = build_selected_pipeline(selection, config)

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == [
        "preprocess", "model"
    ]

    estimator = pipeline.named_steps["model"]

    assert estimator.n_estimators == 200
    assert estimator.random_state == 42

    clone(pipeline)


@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "classification"),
        ("criterion", "f1"),
        ("test_evaluated", True),
    ],
)
def test_rejects_invalid_selection_metadata(
    selection, config, field, value
):
    invalid = deepcopy(selection)
    invalid[field] = value

    with pytest.raises(ValueError):
        build_selected_pipeline(invalid, config)


def test_rejects_unlocked_final_test(selection, config):
    config = deepcopy(config)
    config["evaluation"]["final_test_locked"] = False

    with pytest.raises(PermissionError):
        build_selected_pipeline(selection, config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "unsupported_model"),
        ("configuration", "unknown"),
        ("representation", "lda"),
        ("params", None),
    ],
)
def test_rejects_invalid_selected_configuration(
    selection, config, field, value
):
    invalid = deepcopy(selection)
    invalid["selected"][field] = value

    with pytest.raises(ValueError):
        build_selected_pipeline(invalid, config)


def test_accepts_valid_partial_parameters(selection, config):
    """Match the shared freeze_selection parameter contract."""
    from sklearn.base import clone

    partial = deepcopy(selection)
    partial["selected"]["model"] = "ridge"
    partial["selected"]["configuration"] = "tuned"
    partial["selected"]["params"] = {"alpha": 0.1}

    pipeline = build_selected_pipeline(partial, config)

    estimator = pipeline.named_steps["model"]

    assert estimator.alpha == 0.1
    assert estimator.fit_intercept is True

    clone(pipeline)


def test_rejects_unsupported_hyperparameter(selection, config):
    invalid = deepcopy(selection)

    invalid["selected"]["params"][
        "not_a_real_parameter"
    ] = 123

    with pytest.raises(ValueError):
        build_selected_pipeline(invalid, config)


def test_rejects_ineligible_reduced_configuration(
    selection, config
):
    invalid = deepcopy(selection)
    invalid["selected"]["model"] = "random_forest"
    invalid["selected"]["representation"] = "pca"

    with pytest.raises(ValueError):
        build_selected_pipeline(invalid, config)


# ------------------------------------------------------------
# Frozen-selection verification using TEMPORARY files only
# ------------------------------------------------------------

import json

import src.regression.finalization as finalization


def temporary_selection_path(tmp_path, monkeypatch, selection):
    """Write a test fixture outside the official outputs directory."""

    monkeypatch.setattr(
        finalization,
        "PROJECT_ROOT",
        tmp_path,
    )

    path = tmp_path / "outputs" / "regression" / "selection.json"
    path.parent.mkdir(parents=True)

    path.write_text(
        json.dumps(selection, indent=2) + "\n",
        encoding="utf-8",
    )

    return path


def test_valid_frozen_selection_is_read_only(
    tmp_path, monkeypatch, config, selection
):
    from hashlib import sha256

    path = temporary_selection_path(
        tmp_path, monkeypatch, selection
    )

    original = path.read_bytes()
    digest = sha256(original).hexdigest()

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Verification must not fit a model.")

    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)

    verified = finalization.verify_frozen_selection(config)

    assert verified == selection
    assert path.read_bytes() == original
    assert sha256(path.read_bytes()).hexdigest() == digest

    assert not (
        tmp_path / "outputs" / "regression" / "results.json"
    ).exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "ridge"),
        ("configuration", "baseline"),
        ("representation", "pca"),
    ],
)
def test_frozen_selection_rejects_tampering(
    tmp_path, monkeypatch, config, selection, field, value
):
    tampered = deepcopy(selection)
    tampered["selected"][field] = value

    path = temporary_selection_path(
        tmp_path, monkeypatch, tampered
    )

    original = path.read_bytes()

    with pytest.raises(ValueError, match="differs"):
        finalization.verify_frozen_selection(config)

    assert path.read_bytes() == original


def test_frozen_selection_rejects_parameter_tampering(
    tmp_path, monkeypatch, config, selection
):
    tampered = deepcopy(selection)
    tampered["selected"]["params"]["n_estimators"] = 999

    path = temporary_selection_path(
        tmp_path, monkeypatch, tampered
    )

    original = path.read_bytes()

    with pytest.raises(ValueError, match="differs"):
        finalization.verify_frozen_selection(config)

    assert path.read_bytes() == original


def test_frozen_selection_rejects_unlocked_test(
    tmp_path, monkeypatch, config, selection
):
    temporary_selection_path(
        tmp_path, monkeypatch, selection
    )

    unlocked = deepcopy(config)
    unlocked["evaluation"]["final_test_locked"] = False

    with pytest.raises(PermissionError, match="lock"):
        finalization.verify_frozen_selection(unlocked)


def test_frozen_selection_requires_file(
    tmp_path, monkeypatch, config
):
    monkeypatch.setattr(
        finalization,
        "PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="not frozen"):
        finalization.verify_frozen_selection(config)


def test_frozen_selection_rejects_evaluated_marker(
    tmp_path, monkeypatch, config, selection
):
    tampered = deepcopy(selection)
    tampered["test_evaluated"] = True

    path = temporary_selection_path(
        tmp_path, monkeypatch, tampered
    )

    original = path.read_bytes()

    with pytest.raises(ValueError, match="differs"):
        finalization.verify_frozen_selection(config)

    assert path.read_bytes() == original


# ------------------------------------------------------------
# Final fitting and artifact persistence: synthetic data only
# ------------------------------------------------------------

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor


def setup_synthetic_final_fit(
    tmp_path, monkeypatch, config, selection
):
    """Isolate fitting from the real project data and outputs."""

    monkeypatch.setattr(
        finalization,
        "PROJECT_ROOT",
        tmp_path,
    )

    calls = []

    def fake_verify(received_config):
        assert received_config is config
        calls.append("verify")
        return deepcopy(selection)

    def fake_manifest(received_config):
        assert received_config is config
        calls.append("manifest")
        return {"schema_version": 1, "task": "regression"}

    monkeypatch.setattr(
        finalization,
        "verify_regression_evidence_manifest",
        fake_manifest,
    )

    def fake_pipeline(received_selection, received_config):
        assert received_selection == selection
        assert received_config is config
        calls.append("build")
        return DummyRegressor(strategy="mean")

    def fake_data(task, split, received_config):
        assert task == "regression"
        assert split == "train_validation"
        assert received_config is config

        calls.append("data")

        X = pd.DataFrame({
            "feature": [1.0, 2.0, 3.0, 4.0],
        })

        y = pd.Series([10.0, 20.0, 30.0, 40.0])

        return X, y

    monkeypatch.setattr(
        finalization,
        "verify_frozen_selection",
        fake_verify,
    )

    monkeypatch.setattr(
        finalization,
        "build_selected_pipeline",
        fake_pipeline,
    )

    monkeypatch.setattr(
        "src.data.splits.get_task_data",
        fake_data,
    )

    return calls


def test_final_fit_requires_authorization(
    tmp_path, monkeypatch, config, selection
):
    calls = setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    with pytest.raises(PermissionError, match="authorization"):
        finalization.fit_and_save_selected_regression(config)

    assert calls == []
    assert not (tmp_path / "artifacts").exists()


def test_final_fit_rejects_unlocked_configuration(
    tmp_path, monkeypatch, config, selection
):
    config = deepcopy(config)
    config["evaluation"]["final_test_locked"] = False

    calls = setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    with pytest.raises(PermissionError, match="lock"):
        finalization.fit_and_save_selected_regression(
            config, authorized=True
        )

    assert calls == []


def test_final_fit_saves_and_reloads_synthetic_pipeline(
    tmp_path, monkeypatch, config, selection
):
    import joblib

    calls = setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    destination = finalization.fit_and_save_selected_regression(
        config,
        authorized=True,
    )

    assert destination == (
        tmp_path / "artifacts"
        / "regression"
        / "final_pipeline.joblib"
    )

    assert destination.is_file()
    assert calls == ["verify", "manifest", "build", "data"]

    restored = joblib.load(destination)

    predictions = restored.predict(
        pd.DataFrame({"feature": [5.0, 6.0]})
    )

    np.testing.assert_allclose(
        predictions,
        [25.0, 25.0],
    )

    # A second invocation must not overwrite the existing file.
    original = destination.read_bytes()

    with pytest.raises(FileExistsError):
        finalization.fit_and_save_selected_regression(
            config,
            authorized=True,
        )

    assert destination.read_bytes() == original

    # Temporary serialization files must be removed.
    assert not list(destination.parent.glob(
        ".final_pipeline_*.joblib.tmp"
    ))


def test_final_fit_rejects_missing_frozen_selection(
    tmp_path, monkeypatch, config
):
    monkeypatch.setattr(
        finalization,
        "PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="not frozen"):
        finalization.fit_and_save_selected_regression(
            config,
            authorized=True,
        )

    assert not (
        tmp_path / "artifacts"
        / "regression"
        / "final_pipeline.joblib"
    ).exists()


def test_final_fit_serialization_failure_cleans_up(
    tmp_path, monkeypatch, config, selection
):
    import joblib

    setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    def broken_dump(model, file):
        file.write(b"incomplete artifact")
        raise RuntimeError("simulated serialization failure")

    monkeypatch.setattr(joblib, "dump", broken_dump)

    with pytest.raises(
        RuntimeError,
        match="simulated serialization failure",
    ):
        finalization.fit_and_save_selected_regression(
            config, authorized=True
        )

    directory = tmp_path / "artifacts" / "regression"

    assert not (directory / "final_pipeline.joblib").exists()
    assert not list(directory.glob(".final_pipeline_*.joblib.tmp"))


def test_final_fit_reload_failure_cleans_up(
    tmp_path, monkeypatch, config, selection
):
    import joblib

    setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    def broken_load(path):
        raise RuntimeError("simulated reload failure")

    monkeypatch.setattr(joblib, "load", broken_load)

    with pytest.raises(
        RuntimeError,
        match="simulated reload failure",
    ):
        finalization.fit_and_save_selected_regression(
            config, authorized=True
        )

    directory = tmp_path / "artifacts" / "regression"

    assert not (directory / "final_pipeline.joblib").exists()
    assert not list(directory.glob(".final_pipeline_*.joblib.tmp"))


def test_final_fit_never_deletes_competing_artifact(
    tmp_path, monkeypatch, config, selection
):
    import os

    setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    from pathlib import Path

    original_link = os.link
    competing_content = b"another process owns this artifact"

    def competing_link(source, destination, *args, **kwargs):
        destination = Path(destination)
        destination.write_bytes(competing_content)
        raise FileExistsError("simulated competing publication")

    monkeypatch.setattr(os, "link", competing_link)

    try:
        with pytest.raises(
            FileExistsError,
            match="simulated competing publication",
        ):
            finalization.fit_and_save_selected_regression(
                config, authorized=True
            )
    finally:
        monkeypatch.setattr(os, "link", original_link)

    directory = tmp_path / "artifacts" / "regression"
    destination = directory / "final_pipeline.joblib"

    assert destination.read_bytes() == competing_content

    assert not list(directory.glob(".final_pipeline_*.joblib.tmp"))


def test_final_fit_refuses_missing_manifest(
    tmp_path, monkeypatch, config, selection
):
    calls = setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    def missing_manifest(received_config):
        assert received_config is config
        calls.append("manifest")
        raise FileNotFoundError(
            "Regression evidence manifest is missing."
        )

    monkeypatch.setattr(
        finalization,
        "verify_regression_evidence_manifest",
        missing_manifest,
    )

    with pytest.raises(FileNotFoundError, match="manifest"):
        finalization.fit_and_save_selected_regression(
            config,
            authorized=True,
        )

    assert calls == ["verify", "manifest"]

    assert not (
        tmp_path / "artifacts"
        / "regression"
        / "final_pipeline.joblib"
    ).exists()


# ------------------------------------------------------------
# Evidence-manifest integrity using temporary snapshots
# ------------------------------------------------------------

import hashlib


def prepare_temporary_evidence_snapshot(
    tmp_path, monkeypatch
):
    """Copy the selection evidence into a temporary test location."""

    original_root = finalization.PROJECT_ROOT

    for relative in finalization.REGRESSION_EVIDENCE_FILES:
        source = original_root / relative
        assert source.is_file()

        destination = tmp_path / relative
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        destination.write_bytes(source.read_bytes())

    monkeypatch.setattr(
        finalization,
        "PROJECT_ROOT",
        tmp_path,
    )

    selection_path = (
        tmp_path / "outputs"
        / "regression"
        / "selection.json"
    )

    selection_path.write_text(
        json.dumps(
            {
                "task": "regression",
                "criterion": "mae",
                "selected": {"model": "random_forest"},
                "test_evaluated": False,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    fingerprints = (
        finalization._regression_evidence_fingerprints()
    )

    manifest_path = (
        tmp_path / "outputs"
        / "regression"
        / "evidence_manifest.json"
    )

    manifest = {
        "schema_version": 1,
        "task": "regression",
        "selection_sha256": hashlib.sha256(
            selection_path.read_bytes()
        ).hexdigest(),
        "evidence_sha256": fingerprints,
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return selection_path, manifest_path


def test_evidence_manifest_accepts_valid_snapshot(
    tmp_path, monkeypatch, config
):
    selection_path, manifest_path = (
        prepare_temporary_evidence_snapshot(
            tmp_path, monkeypatch
        )
    )

    selection_original = selection_path.read_bytes()
    manifest_original = manifest_path.read_bytes()

    verified = finalization.verify_regression_evidence_manifest(
        config
    )

    assert verified["schema_version"] == 1
    assert len(verified["evidence_sha256"]) == 4
    assert selection_path.read_bytes() == selection_original
    assert manifest_path.read_bytes() == manifest_original


@pytest.mark.parametrize(
    "relative_path",
    finalization.REGRESSION_EVIDENCE_FILES,
)
def test_evidence_manifest_rejects_modified_evidence(
    tmp_path, monkeypatch, config, relative_path
):
    prepare_temporary_evidence_snapshot(
        tmp_path, monkeypatch
    )

    evidence_path = tmp_path / relative_path

    with evidence_path.open("ab") as file:
        file.write(b"\nSIMULATED_MODIFICATION")

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):
        finalization.verify_regression_evidence_manifest(
            config
        )


def test_evidence_manifest_rejects_modified_selection(
    tmp_path, monkeypatch, config
):
    selection_path, _ = (
        prepare_temporary_evidence_snapshot(
            tmp_path, monkeypatch
        )
    )

    with selection_path.open("ab") as file:
        file.write(b"\nSIMULATED_MODIFICATION")

    with pytest.raises(
        ValueError,
        match="selection checksum mismatch",
    ):
        finalization.verify_regression_evidence_manifest(
            config
        )


def test_evidence_manifest_rejects_missing_manifest(
    tmp_path, monkeypatch, config
):
    _, manifest_path = (
        prepare_temporary_evidence_snapshot(
            tmp_path, monkeypatch
        )
    )

    manifest_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="manifest is missing",
    ):
        finalization.verify_regression_evidence_manifest(
            config
        )


def test_evidence_manifest_rejects_incomplete_manifest(
    tmp_path, monkeypatch, config
):
    _, manifest_path = (
        prepare_temporary_evidence_snapshot(
            tmp_path, monkeypatch
        )
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest["evidence_sha256"].pop(
        "outputs/regression/results.csv"
    )

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Incomplete regression evidence manifest",
    ):
        finalization.verify_regression_evidence_manifest(
            config
        )


def test_evidence_manifest_rejects_unlocked_test(
    tmp_path, monkeypatch, config
):
    prepare_temporary_evidence_snapshot(
        tmp_path, monkeypatch
    )

    unlocked = deepcopy(config)
    unlocked["evaluation"]["final_test_locked"] = False

    with pytest.raises(PermissionError, match="lock"):
        finalization.verify_regression_evidence_manifest(
            unlocked
        )


def test_interrupted_freeze_fails_closed(
    tmp_path, monkeypatch, config, selection
):
    """An interrupted freeze cannot authorize final fitting."""

    import src.evaluation.comparison as comparison

    monkeypatch.setattr(finalization, "PROJECT_ROOT", tmp_path)

    output = tmp_path / "outputs" / "regression"
    output.mkdir(parents=True)

    selection_path = output / "selection.json"
    manifest_path = output / "evidence_manifest.json"

    calls = []

    def fake_fingerprints():
        calls.append("fingerprint")
        if calls.count("fingerprint") == 1:
            return {"evidence": "before"}
        return {"evidence": "changed"}

    def fake_freeze(task, received_config):
        assert task == "regression"
        assert received_config is config
        calls.append("freeze")
        selection_path.write_text(
            json.dumps(selection),
            encoding="utf-8",
        )
        return deepcopy(selection)

    monkeypatch.setattr(
        finalization,
        "_regression_evidence_fingerprints",
        fake_fingerprints,
    )
    monkeypatch.setattr(
        comparison,
        "freeze_selection",
        fake_freeze,
    )

    with pytest.raises(ValueError, match="changed"):
        finalization.freeze_regression_with_manifest(config)

    assert selection_path.is_file()
    assert not manifest_path.exists()
    assert calls == ["fingerprint", "freeze", "fingerprint"]

    with pytest.raises(FileNotFoundError, match="manifest"):
        finalization.verify_regression_evidence_manifest(config)

    # The existing freeze cannot silently be repeated.
    with pytest.raises(PermissionError, match="already exists"):
        finalization.freeze_regression_with_manifest(config)


# Cross-platform verification of the existing manifest v1 format.
@pytest.mark.parametrize(
    "relative_path",
    [
        *finalization.REGRESSION_EVIDENCE_FILES,
        "outputs/regression/selection.json",
    ],
)
@pytest.mark.parametrize("ending", ["lf", "crlf"])
def test_frozen_manifest_accepts_newline_conversion(
    tmp_path, monkeypatch, config, relative_path, ending
):
    prepare_temporary_evidence_snapshot(tmp_path, monkeypatch)

    path = tmp_path / relative_path
    original = path.read_bytes()
    canonical = original.replace(b"\r\n", b"\n")

    converted = (
        canonical if ending == "lf"
        else canonical.replace(b"\n", b"\r\n")
    )

    path.write_bytes(converted)

    verified = finalization.verify_regression_evidence_manifest(config)
    assert verified["task"] == "regression"
    assert path.read_bytes() == converted


@pytest.mark.parametrize(
    "relative_path",
    [
        *finalization.REGRESSION_EVIDENCE_FILES,
        "outputs/regression/selection.json",
    ],
)
def test_frozen_manifest_rejects_content_tampering_after_crlf_conversion(
    tmp_path, monkeypatch, config, relative_path
):
    prepare_temporary_evidence_snapshot(tmp_path, monkeypatch)

    path = tmp_path / relative_path
    canonical = path.read_bytes().replace(b"\r\n", b"\n")
    converted = canonical.replace(b"\n", b"\r\n")
    path.write_bytes(converted + b"UNAUTHORIZED_CONTENT")

    with pytest.raises(ValueError, match="checksum mismatch"):
        finalization.verify_regression_evidence_manifest(config)


def test_finalization_to_handbook_export_contract(
    tmp_path, monkeypatch, config, selection
):
    """Synthetic finalization -> export; no official model or test access."""
    import csv
    import hashlib
    import json

    from scripts import export_regression_contract as exporter

    calls = setup_synthetic_final_fit(
        tmp_path, monkeypatch, config, selection
    )

    # Exercise the actual finalization function using synthetic data.
    legacy = finalization.fit_and_save_selected_regression(
        config, authorized=True
    )

    assert legacy.name == "final_pipeline.joblib"
    assert legacy.is_file()
    assert calls == ["verify", "manifest", "build", "data"]

    original_digest = hashlib.sha256(
        legacy.read_bytes()
    ).hexdigest()

    output = tmp_path / "outputs" / "regression"
    output.mkdir(parents=True, exist_ok=True)

    selected = selection["selected"]

    (output / "selection.json").write_text(
        json.dumps(selection), encoding="utf-8"
    )

    synthetic_metrics = {
        "mae": 1.0,
        "mse": 2.0,
        "rmse": 2.0 ** 0.5,
        "r2": 0.8,
    }

    (output / "final_test_evaluation.json").write_text(
        json.dumps({
            "task": "regression",
            "status": "completed",
            "model": selected["model"],
            "configuration": selected["configuration"],
            "representation": selected["representation"],
            "split": "test",
            "test_rows": 2,
            "split_hash": "a" * 64,
            "metrics": synthetic_metrics,
            "artifact": "artifacts/regression/final_pipeline.joblib",
            "test_evaluated": True,
        }),
        encoding="utf-8",
    )

    with (output / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "configuration", "representation",
            "evaluation_split", "metrics",
        ])
        writer.writeheader()
        writer.writerow({
            "model": selected["model"],
            "configuration": selected["configuration"],
            "representation": selected["representation"],
            "evaluation_split": "validation",
            "metrics": json.dumps(synthetic_metrics),
        })

    # Use the synthetic workspace while retaining the real exporter logic.
    monkeypatch.setattr(exporter, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        exporter, "load_config_for_tasks",
        lambda tasks: config,
    )
    monkeypatch.setattr(
        exporter, "verify_frozen_selection",
        lambda received: selection,
    )
    monkeypatch.setattr(
        exporter, "verify_regression_evidence_manifest",
        lambda received: {"task": "regression"},
    )
    monkeypatch.setattr(
        exporter.subprocess, "check_output",
        lambda *args, **kwargs: "b" * 40,
    )

    exporter.main()

    destination = (
        tmp_path / "artifacts" / "regression"
        / "best_pipeline.joblib"
    )
    metadata_path = destination.parent / "metadata.json"

    assert destination.is_file()
    assert metadata_path.is_file()

    assert hashlib.sha256(
        destination.read_bytes()
    ).hexdigest() == original_digest

    assert hashlib.sha256(
        legacy.read_bytes()
    ).hexdigest() == original_digest

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["artifact_sha256"] == original_digest
    assert metadata["model_name"] == selected["model"]
    assert metadata["best_params"] == selected["params"]
    assert metadata["test_metrics"] == synthetic_metrics
    assert metadata["training_commit"] == "b" * 40

    # The exporter must refuse to overwrite an existing export.
    with pytest.raises(FileExistsError):
        exporter.main()

def test_checksum_write_failure_leaves_no_published_model(
    tmp_path, monkeypatch
):
    import joblib
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from src.data import splits

    monkeypatch.setattr(finalization, "PROJECT_ROOT", tmp_path)

    monkeypatch.setattr(
        finalization,
        "verify_frozen_selection",
        lambda config: {"test_evaluated": False},
    )
    monkeypatch.setattr(
        finalization,
        "verify_regression_evidence_manifest",
        lambda config: None,
    )

    class FakePipeline:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    pipeline = FakePipeline()

    monkeypatch.setattr(
        finalization, "build_selected_pipeline",
        lambda selection, config: pipeline,
    )
    monkeypatch.setattr(
        splits, "get_task_data",
        lambda *args: (pd.DataFrame({"x": [1, 2]}), [1, 2]),
    )
    monkeypatch.setattr(
        joblib, "dump",
        lambda model, file: file.write(b"fake model"),
    )
    monkeypatch.setattr(joblib, "load", lambda path: pipeline)

    folder = tmp_path / "artifacts" / "regression"
    folder.mkdir(parents=True)

    existing = folder / "existing.txt"
    existing.write_text("keep me", encoding="utf-8")

    original_write = Path.write_text

    def fail_checksum_write(path, *args, **kwargs):
        if path.suffix == ".sha256":
            raise OSError("Simulated checksum write failure")
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_checksum_write)

    config = {
        "evaluation": {"final_test_locked": True},
        "paths": {"artifacts": "artifacts"},
    }

    with pytest.raises(OSError, match="checksum write failure"):
        finalization.fit_and_save_selected_regression(
            config, authorized=True
        )

    assert not (folder / "final_pipeline.joblib").exists()
    assert not (folder / "final_pipeline.sha256").exists()
    assert existing.read_text(encoding="utf-8") == "keep me"