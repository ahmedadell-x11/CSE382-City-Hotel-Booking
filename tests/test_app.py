from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import json
import sys

import pandas as pd
import pytest

import src.app.cli as cli
from src.app.cli import build_parser
from src.app.input_validation import validate_booking, EXPECTED_FEATURES


# Check that the CLI recognizes prepare
def test_prepare_command():
    parser = build_parser()
    args = parser.parse_args(["prepare"])

    assert args.command == "prepare"


# Check that the CLI recognizes analyze
def test_analyze_command():
    parser = build_parser()
    args = parser.parse_args(["analyze"])

    assert args.command == "analyze"


# Check that the example booking is valid
def test_example_booking():
    path = Path(__file__).resolve().parents[1] / "examples" / "booking.json"

    with open(path, encoding="utf-8") as file:
        booking = json.load(file)

    frame = validate_booking(booking, list(EXPECTED_FEATURES))

    assert frame.shape == (1, 18)


# Check that the CLI recognizes Ridge training
def test_train_command():
    parser = build_parser()
    args = parser.parse_args([
        "train", "--task", "regression", "--model", "ridge"
    ])

    assert args.command == "train"
    assert args.task == "regression"
    assert args.model == "ridge"


# Check that the CLI recognizes K-Means
def test_cluster_command():
    parser = build_parser()
    args = parser.parse_args([
        "cluster", "--algorithm", "kmeans"
    ])

    assert args.command == "cluster"
    assert args.algorithm == "kmeans"


# Check that the CLI recognizes comparison
def test_compare_command():
    parser = build_parser()
    args = parser.parse_args([
        "compare", "--task", "all"
    ])

    assert args.command == "compare"
    assert args.task == "all"


# Check that classification calls the shared baseline runner
def test_classification_calls_runner(monkeypatch):
    from scripts import run_classification_baselines as runner

    calls = []
    config = {"example": True}

    monkeypatch.setattr(
        cli, "load_config_for_tasks",
        lambda *a, **k: config
    )

    monkeypatch.setattr(
        runner, "main",
        lambda **kwargs: calls.append(kwargs)
    )

    cli.run_train(
        "config.yaml",
        "classification",
        "logistic_regression"
    )

    assert calls[0]["config"] == config
    assert calls[0]["model"] == "logistic_regression"


# Check that clustering saves results and preserves other models
def test_cluster_saves_results(tmp_path, monkeypatch):
    folder = tmp_path / "outputs" / "clustering"
    folder.mkdir(parents=True)

    (folder / "sample_indices.csv").write_text(
        "row_id\n10\n11\n"
    )

    old_record = {
        "experiment_id": (
            "clustering:gmm:baseline:original:cluster_sample:common_sample"
        ),
        "model": "gmm",
        "parameters": "{}",
        "metrics": "{}",
        "training_time": 1.0,
        "seed": 42,
    }

    pd.DataFrame([old_record]).to_csv(
        folder / "results.csv", index=False
    )

    config = {
        "paths": {"outputs": "outputs"},
        "project": {"random_state": 42},
    }

    data = pd.DataFrame({"Adults": [2, 3]}, index=[10, 11])

    model = Mock()
    model.get_params.return_value = {"n_clusters": 2}

    result = {
        "model": model,
        "preprocessor": SimpleNamespace(transform=lambda x: x),
        "labels": [0, 1],
        "row_ids": [10, 11],
        "fit_seconds": 1.0,
    }

    saved = []

    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        cli, "load_config_for_tasks", lambda *a, **k: config
    )
    monkeypatch.setattr(
        cli, "train_cluster_model", lambda *a: result
    )
    monkeypatch.setattr(
        cli, "get_task_data", lambda *a: (data, None)
    )
    monkeypatch.setattr(
        cli, "evaluate_clusters", lambda *a, **k: {
            "silhouette": 0.5,
            "davies_bouldin": 1.0,
        }
    )
    monkeypatch.setattr(
        cli, "write_results", lambda *a: saved.append(a)
    )

    cli.run_cluster("config.yaml", "kmeans")

    assert len(saved) == 1
    assert saved[0][0] == "clustering"

    models = [record["model"] for record in saved[0][1]]

    assert models == ["gmm", "kmeans"]
    assert (folder / "cluster_assignments.csv").exists()


# Check that unsupported clustering options are rejected
def test_cluster_rejects_all():
    parser = build_parser()

    with pytest.raises(SystemExit) as error:
        parser.parse_args(["cluster", "--algorithm", "all"])

    assert error.value.code == 2


# Check that compare uses the shared comparison function
def test_compare_uses_shared_results(monkeypatch, capsys):
    comparison = ModuleType("src.evaluation.comparison")

    comparison.compare_results = lambda config: pd.DataFrame([
        {
            "task": "regression",
            "model": "ridge",
            "configuration": "baseline",
            "representation": "original",
            "evaluation_split": "validation",
            "metrics": {"r2": 0.6},
        },
        {
            "task": "classification",
            "model": "logistic_regression",
            "configuration": "baseline",
            "representation": "original",
            "evaluation_split": "validation",
            "metrics": {"f1": 0.4},
        },
    ])

    monkeypatch.setitem(
        sys.modules, "src.evaluation.comparison", comparison
    )
    monkeypatch.setattr(
        cli, "load_config_for_tasks", lambda *a, **k: {}
    )

    cli.run_compare("config.yaml", "regression")

    output = capsys.readouterr().out

    assert "ridge" in output
    assert "logistic_regression" not in output


# Check that frozen classification results are protected
def test_frozen_classification_is_protected(tmp_path, monkeypatch):
    from scripts import run_classification_baselines as runner

    folder = tmp_path / "outputs" / "classification"
    folder.mkdir(parents=True)

    (folder / "selection.json").write_text("{}")

    config = {
        "paths": {"outputs": "outputs"},
        "evaluation": {
            "final_test_locked": True,
            "cv_folds": 5,
        },
        "project": {"random_state": 42},
        "task_settings": {
            "classification": {
                "decision_threshold": 0.5,
                "models": {
                    "logistic_regression": {},
                    "decision_tree": {},
                    "random_forest": {},
                },
            },
        },
    }

    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        cli, "load_config_for_tasks",
        lambda *a, **k: config
    )

    with pytest.raises(PermissionError, match="frozen"):
        cli.run_train(
            "config.yaml",
            "classification",
            "logistic_regression"
        )