import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import src.regression.final_evaluation as evaluation


@pytest.fixture
def setup_test(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "PROJECT_ROOT", tmp_path)

    folder = tmp_path / "artifacts" / "regression"
    folder.mkdir(parents=True)

    model = folder / "final_pipeline.joblib"
    model.write_bytes(b"fake model")

    checksum_path = model.with_suffix(".sha256")

    checksum_path.write_text(
        hashlib.sha256(b"fake model").hexdigest(),
        encoding="utf-8",
    )

    output = tmp_path / "outputs" / "regression"
    output.mkdir(parents=True)

    config = {
        "evaluation": {"final_test_locked": True},
        "paths": {
            "artifacts": "artifacts",
            "outputs": "outputs",
        },
    }

    selection = {
        "test_evaluated": False,
        "selected": {
            "model": "random_forest",
            "configuration": "tuned",
            "representation": "original",
            "params": {"n_estimators": 2},
        },
    }

    monkeypatch.setattr(
        evaluation, "verify_frozen_selection", lambda _: selection
    )
    monkeypatch.setattr(
        evaluation, "verify_regression_evidence_manifest", lambda _: None
    )
    monkeypatch.setattr(
        evaluation, "_validate_pipeline", lambda *args: None
    )
    monkeypatch.setattr(
        evaluation, "load_splits",
        lambda _: {"manifest": {"split_hash": "synthetic"}},
    )

    X = pd.DataFrame({"LeadTime": [10, 20, 30]})
    y = pd.Series([80, 90, 100])

    monkeypatch.setattr(
        evaluation, "get_task_data", lambda *args: (X, y)
    )

    estimator = SimpleNamespace(
        get_params=lambda **kwargs: {"n_estimators": 2}
    )
    pipeline = SimpleNamespace(
        named_steps={"model": estimator},
        predict=lambda X: [80, 90, 100],
    )

    monkeypatch.setattr(evaluation.joblib, "load", lambda _: pipeline)
    monkeypatch.setattr(
        evaluation, "regression_metrics", lambda *args: {"mae": 0.0}
    )

    return config, model, output


def test_valid_checksum_and_test_rows(setup_test):
    config, _, _ = setup_test

    result = evaluation.evaluate_once(config)

    assert result["test_rows"] == 3
    assert result["status"] == "completed"


def test_rejects_invalid_checksum(setup_test):
    config, model, _ = setup_test
    model.write_bytes(b"changed model")

    with pytest.raises(ValueError, match="checksum mismatch"):
        evaluation.evaluate_once(config)


def test_preserves_completed_result(setup_test):
    config, _, output = setup_test

    path = output / "final_test_evaluation.json"
    original = json.dumps({"test_rows": 8015, "test_evaluated": True})
    path.write_text(original)

    with pytest.raises(FileExistsError):
        evaluation.evaluate_once(config)

    assert path.read_text() == original

def test_evaluation_then_export(setup_test, tmp_path, monkeypatch):
    from scripts import export_regression_contract as exporter
    import csv

    config, model, output = setup_test

    selected = {
        "model": "random_forest",
        "configuration": "tuned",
        "representation": "original",
        "params": {"n_estimators": 2},
    }

    metrics = {
        "mae": 0.0,
        "mse": 0.0,
        "rmse": 0.0,
        "r2": 1.0,
    }

    monkeypatch.setattr(
        evaluation, "regression_metrics", lambda *args: metrics
    )
    monkeypatch.setattr(exporter, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(exporter, "load_config_for_tasks", lambda *args: config)
    monkeypatch.setattr(exporter, "verify_frozen_selection", lambda _: None)
    monkeypatch.setattr(
        exporter, "verify_regression_evidence_manifest", lambda _: None
    )
    monkeypatch.setattr(
        exporter.subprocess, "check_output", lambda *args, **kwargs: "a" * 40
    )
    monkeypatch.setattr(
        exporter.importlib.metadata, "version", lambda _: "test"
    )

    (output / "selection.json").write_text(
        json.dumps({"selected": selected}), encoding="utf-8"
    )

    with (output / "results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model", "configuration", "representation",
                "evaluation_split", "metrics",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "model": selected["model"],
            "configuration": selected["configuration"],
            "representation": selected["representation"],
            "evaluation_split": "validation",
            "metrics": json.dumps(metrics),
        })

    # Export must wait for the evaluation result.
    with pytest.raises(FileNotFoundError):
        exporter.main()

    # Evaluate synthetic data, then export.
    evaluation.evaluate_once(config)
    exporter.main()

    exported = model.with_name("best_pipeline.joblib")
    metadata = json.loads(
        model.with_name("metadata.json").read_text(encoding="utf-8")
    )

    assert exported.read_bytes() == model.read_bytes()
    assert metadata["artifact_sha256"] == hashlib.sha256(
        model.read_bytes()
    ).hexdigest()
    