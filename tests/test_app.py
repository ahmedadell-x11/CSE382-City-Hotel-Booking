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
@pytest.fixture
def cluster_case(tmp_path, monkeypatch):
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

    metrics = {
        "silhouette": 0.5,
        "davies_bouldin": 1.0,
        "n_clusters": 2,
        "cluster_sizes": {"0": 1, "1": 1},
    }

    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "load_config_for_tasks", lambda *a, **k: config)
    monkeypatch.setattr(cli, "train_cluster_model", lambda *a, **k: result)
    monkeypatch.setattr(cli, "get_task_data", lambda *a: (data, None))
    monkeypatch.setattr(cli, "evaluate_clusters", lambda *a, **k: metrics)

    folder = tmp_path / "outputs" / "clustering"
    return folder, model, metrics


def test_cluster_saves_results(cluster_case):
    folder, _, _ = cluster_case

    cli.run_cluster("config.yaml", "kmeans")

    assert (folder / "results.csv").exists()
    assert (folder / "cluster_assignments.csv").exists()
    assert (folder / "sample_indices.csv").exists()

    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    cli.run_cluster("config.yaml", "kmeans")

    assert before == {
        p.name: p.read_bytes() for p in folder.iterdir()
    }


@pytest.mark.parametrize(
    "conflict", ["parameters", "metrics", "split_hash", "sample_id"]
)
def test_cluster_rejects_conflicting_evidence(cluster_case, conflict):
    folder, model, metrics = cluster_case

    cli.run_cluster("config.yaml", "kmeans")

    if conflict == "parameters":
        model.get_params.return_value = {"n_clusters": 3}
    elif conflict == "metrics":
        metrics["silhouette"] = 0.6
    else:
        path = folder / "results.csv"
        frame = pd.read_csv(path)
        frame.loc[0, conflict] = "different"
        frame.to_csv(path, index=False)

    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    with pytest.raises(ValueError, match="conflict"):
        cli.run_cluster("config.yaml", "kmeans")

    assert before == {
        p.name: p.read_bytes() for p in folder.iterdir()
    }


def test_cluster_logging_failure_preserves_artifacts(cluster_case, monkeypatch):
    folder, _, _ = cluster_case

    cli.run_cluster("config.yaml", "gmm")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    def failing_logger(task, records, config):
        staged = Path(config["paths"]["outputs"]) / "clustering"
        (staged / "results.csv").write_text("partial")
        raise ValueError("logging failed")

    monkeypatch.setattr(cli, "write_results", failing_logger)

    with pytest.raises(ValueError, match="logging failed"):
        cli.run_cluster("config.yaml", "kmeans")

    assert before == {
        p.name: p.read_bytes() for p in folder.iterdir()
    }


def test_cluster_publish_failure_rolls_back(cluster_case, monkeypatch):
    folder, _, _ = cluster_case

    cli.run_cluster("config.yaml", "gmm")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    replace = cli.os.replace

    def fail_assignments(source, destination):
        if Path(destination).name == "cluster_assignments.csv":
            raise OSError("replace failed")
        return replace(source, destination)

    monkeypatch.setattr(cli.os, "replace", fail_assignments)

    with pytest.raises(OSError, match="replace failed"):
        cli.run_cluster("config.yaml", "kmeans")

    assert before == {
        p.name: p.read_bytes() for p in folder.iterdir()
    }
    assert (folder / "cluster_assignments.csv").exists()


# Check that unsupported clustering options are rejected
def test_cluster_accepts_all():
    parser = build_parser()

    args = parser.parse_args([
        "cluster", "--algorithm", "all", "--optimize"
    ])

    assert args.algorithm == "all"
    assert args.optimize is True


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

def test_cluster_matches_official_adjusted_results(tmp_path, monkeypatch):
    import shutil

    root = Path(__file__).resolve().parents[1]
    source = root / "outputs" / "clustering"

    if not (root / "data" / "raw" / "H2.csv").exists():
        pytest.skip("Local H2 dataset is required.")

    destination = tmp_path / "outputs" / "clustering"
    destination.mkdir(parents=True)

    for name in ("results.csv", "sample_indices.csv"):
        shutil.copy2(source / name, destination / name)

    records = cli.load_cluster_results(destination / "results.csv")

    baseline = next(
        r for r in records
        if r["model"] == "kmeans"
        and r["configuration"] == "baseline"
    )

    assert baseline["preprocessing"] == "schema_v1:adjusted:dense"

    before = {
        p.name: p.read_bytes() for p in destination.iterdir()
    }

    original_train = cli.train_cluster_model

    def checked_train(*args, **kwargs):
        assert kwargs.get("adjusted") is True
        return original_train(*args, **kwargs)

    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "train_cluster_model", checked_train)

    cli.run_cluster(str(root / "config.yaml"), "kmeans")

    assert before == {
        p.name: p.read_bytes() for p in destination.iterdir()
    }


def test_regression_prediction(tmp_path, monkeypatch, capsys):
    import sys
    from types import ModuleType

    booking = {"example": 1}

    path = tmp_path / "booking.json"
    path.write_text(json.dumps(booking), encoding="utf-8")

    inference = ModuleType("src.regression.inference")
    inference.predict_adr = Mock(return_value=119.53)

    monkeypatch.setitem(
        sys.modules, "src.regression.inference", inference
    )

    cli.run_predict("regression", path)

    inference.predict_adr.assert_called_once_with(booking)

    output = json.loads(capsys.readouterr().out)

    assert output["task"] == "regression"
    assert output["predicted_adr"] == 119.53

def test_predict_rejects_non_object_json(tmp_path):
    path = tmp_path / "booking.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        cli.run_predict("regression", path)


def test_predict_rejects_invalid_json(tmp_path):
    path = tmp_path / "booking.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        cli.run_predict("regression", path)


def test_predict_missing_input(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", [
        "main.py", "predict", "--task", "regression",
        "--input", str(tmp_path / "missing.json"),
    ])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_predict_missing_model(tmp_path, monkeypatch, capsys):
    import sys
    from types import ModuleType

    path = tmp_path / "booking.json"
    path.write_text('{"example": 1}', encoding="utf-8")

    inference = ModuleType("src.regression.inference")
    inference.predict_adr = Mock(
        side_effect=FileNotFoundError("Model is missing")
    )

    monkeypatch.setitem(
        sys.modules, "src.regression.inference", inference
    )
    monkeypatch.setattr(sys, "argv", [
        "main.py", "predict", "--task", "regression",
        "--input", str(path),
    ])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert "Model is missing" in capsys.readouterr().err

def test_interactive_booking(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples/booking.json"
    booking = json.loads(path.read_text(encoding="utf-8-sig"))

    booking["LeadTime"] = 72

    answers = iter(str(booking[f]) for f in EXPECTED_FEATURES)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    result = cli.read_booking()

    assert result["LeadTime"] == 72
    assert len(result) == 18

def test_predict_all(monkeypatch, capsys):
    from src.regression import inference as regression
    from src.classification import inference as classification

    monkeypatch.setattr(regression, "predict_adr", lambda booking: 150.0)
    monkeypatch.setattr(
        classification,
        "predict_cancellation",
        lambda booking: {
            "prediction": 0,
            "cancellation_probability": 0.4,
        },
    )

    path = Path(__file__).resolve().parents[1] / "examples/booking.json"
    cli.run_predict("all", path)

    result = json.loads(capsys.readouterr().out)

    assert result["predicted_adr"] == 150.0
    assert result["prediction"] == 0
    assert result["cancellation_probability"] == 0.4