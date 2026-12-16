from src.app.cli import build_parser
from pathlib import Path
from src.app.input_validation import validate_booking, EXPECTED_FEATURES
import json
import src.app.cli as cli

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

    import json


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

# Check that classification saves results on a fresh run
def test_classification_saves_results(tmp_path, monkeypatch):
    saved = []

    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "load_config_for_tasks",
                        lambda *a, **k: {"paths": {"outputs": "outputs"}})
    monkeypatch.setattr(cli, "train_classifier", lambda *a: None)
    monkeypatch.setattr(cli, "evaluate_classifier",
                        lambda *a, **k: {"metrics": {}})
    monkeypatch.setattr(cli, "evaluate_cv",
                        lambda *a: {"metrics": {}, "total_fit_seconds": 1.0})
    monkeypatch.setattr(cli, "write_results",
                        lambda *a: saved.append(a))

    cli.run_train("config.yaml", "classification", "logistic_regression")

    assert len(saved) == 1
    assert saved[0][0] == "classification"
    assert len(saved[0][1]) == 2