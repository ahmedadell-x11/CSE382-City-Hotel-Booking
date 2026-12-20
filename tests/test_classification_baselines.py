"""Tests for reproducible classification baseline execution."""

import csv
import json

import pytest

from scripts import run_classification_baselines as runner
from scripts import run_classification_baselines as baseline_runner

MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
)


def make_config():
    """Create an isolated approved classification configuration."""

    return {
        "evaluation": {
            "final_test_locked": True,
            "cv_folds": 5,
        },
        "project": {
            "random_state": 42,
        },
        "task_settings": {
            "classification": {
                "decision_threshold": 0.5,
                "models": {
                    model: {} for model in MODELS
                },
            }
        },
        "paths": {
            "outputs": "outputs",
        },
    }


def make_record(model, split, f1=0.5):
    """Create a standardized experiment record."""

    return {
        "experiment_id": (
            f"classification:{model}:baseline:"
            f"original:{split}:supervised"
        ),
        "task": "classification",
        "model": model,
        "configuration": "baseline",
        "representation": "original",
        "preprocessing": "schema_v1:scaled:sparse",
        "parameters": {"random_state": 42},
        "evaluation_split": split,
        "metrics": {"f1": f1},
        "training_time": 1.0,
        "split_hash": "test_split_hash",
        "seed": 42,
        "sample_id": "supervised",
    }


def save_records(path, records):
    """Write records using the shared CSV representation."""

    path.parent.mkdir(parents=True, exist_ok=True)

    serialized = []

    for record in records:
        row = dict(record)
        row["parameters"] = json.dumps(row["parameters"])
        row["metrics"] = json.dumps(row["metrics"])
        serialized.append(row)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(serialized[0].keys()),
        )
        writer.writeheader()
        writer.writerows(serialized)


def configure_runner(monkeypatch, tmp_path, config=None):
    """Replace expensive model operations with deterministic test doubles."""

    config = config or make_config()

    monkeypatch.setattr(
        runner,
        "PROJECT_ROOT",
        tmp_path,
    )

    monkeypatch.setattr(
        runner,
        "load_config_for_tasks",
        lambda tasks: config,
    )

    trained_models = []

    def fake_train(model_name, config, *, split):
        trained_models.append((model_name, split))
        return object()

    def fake_cv(pipeline, config):
        return {
            "metrics": {"f1": 0.4},
            "total_fit_seconds": 2.0,
        }

    def fake_evaluate(
        pipeline,
        model_name,
        config,
        *,
        configuration,
        split,
        representation,
    ):
        return make_record(
            model_name,
            split,
            f1=0.5,
        )

    write_calls = []

    def fake_write_results(task, records, config):
        write_calls.append(list(records))

        output_path = (
            tmp_path
            / config["paths"]["outputs"]
            / "classification"
            / "results.csv"
        )

        save_records(output_path, records)

    monkeypatch.setattr(runner, "train_model", fake_train)
    monkeypatch.setattr(runner, "evaluate_cv", fake_cv)
    monkeypatch.setattr(runner, "evaluate_model", fake_evaluate)
    monkeypatch.setattr(runner, "write_results", fake_write_results)

    return config, trained_models, write_calls


def get_output_path(tmp_path):
    return (
        tmp_path
        / "outputs"
        / "classification"
        / "results.csv"
    )


# ============================================================
# TEST 1: ALL SIX BASELINE RECORDS ARE GENERATED
# ============================================================

def test_all_six_baseline_records_generated(
    monkeypatch,
    tmp_path,
):
    config, trained_models, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
    )

    runner.main()

    assert trained_models == [
        (model, "train")
        for model in MODELS
    ]

    assert len(write_calls) == 1

    records = write_calls[0]

    expected_ids = {
        f"classification:{model}:baseline:original:{split}:supervised"
        for model in MODELS
        for split in ("cv", "validation")
    }

    actual_ids = {
        record["experiment_id"]
        for record in records
    }

    assert expected_ids.issubset(actual_ids)

    assert len(actual_ids) == len(records)


# ============================================================
# TEST 2: UNRELATED EXPERIMENTS ARE PRESERVED
# ============================================================

def test_unrelated_experiments_are_preserved(
    monkeypatch,
    tmp_path,
):
    config, _, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
    )

    output_path = get_output_path(tmp_path)

    unrelated = make_record(
        "logistic_regression",
        "validation",
    )

    unrelated["experiment_id"] = "unrelated:experiment:123"

    save_records(output_path, [unrelated])

    runner.main()

    assert len(write_calls) == 1

    saved_records = write_calls[0]

    saved_ids = {
        record["experiment_id"]
        for record in saved_records
    }

    assert "unrelated:experiment:123" in saved_ids

    assert len(saved_records) == 7


# ============================================================
# TEST 3: DUPLICATE EXPERIMENT IDS ARE REJECTED
# ============================================================

def test_duplicate_experiment_ids_rejected(
    monkeypatch,
    tmp_path,
):
    config, _, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
    )

    output_path = get_output_path(tmp_path)

    duplicate = make_record(
        "logistic_regression",
        "validation",
    )

    save_records(
        output_path,
        [duplicate, duplicate],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate experiment IDs",
    ):
        runner.main()

    assert write_calls == []


# ============================================================
# TEST 4: CONFLICTING EXPERIMENTAL EVIDENCE IS REJECTED
# ============================================================

def test_conflicting_experiment_evidence_rejected(
    monkeypatch,
    tmp_path,
):
    config, _, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
    )

    output_path = get_output_path(tmp_path)

    conflicting = make_record(
        "logistic_regression",
        "cv",
        f1=0.1,
    )

    save_records(
        output_path,
        [conflicting],
    )

    with pytest.raises(
        ValueError,
        match="conflict",
    ):
        runner.main()

    assert write_calls == []


# ============================================================
# TEST 5: FINAL TEST MUST REMAIN LOCKED
# ============================================================

def test_final_test_must_remain_locked(
    monkeypatch,
    tmp_path,
):
    config = make_config()

    config["evaluation"]["final_test_locked"] = False

    _, _, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
        config,
    )

    with pytest.raises(
        PermissionError,
        match="final test set must remain locked",
    ):
        runner.main()

    assert write_calls == []


# ============================================================
# TEST 6: REPEATED EXECUTION DOES NOT REWRITE RESULTS
# ============================================================

def test_repeated_execution_preserves_existing_results(
    monkeypatch,
    tmp_path,
):
    config, _, write_calls = configure_runner(
        monkeypatch,
        tmp_path,
    )

    runner.main()

    assert len(write_calls) == 1

    write_calls.clear()

    output_path = get_output_path(tmp_path)

    original_content = output_path.read_bytes()

    runner.main()

    assert write_calls == []

    assert output_path.read_bytes() == original_content


# ============================================================
# TEST 7: RUNTIME DIFFERENCES DO NOT CAUSE FALSE CONFLICTS
# ============================================================

def test_runtime_difference_is_ignored():
    original = make_record(
        "random_forest",
        "validation",
    )

    reproduced = dict(original)

    reproduced["training_time"] = 25.5

    runner.verify_existing_record(
        original,
        reproduced,
    )


# ============================================================
# TEST 8: ACTUAL METRIC CHANGES ARE REJECTED
# ============================================================

def test_metric_changes_are_rejected():
    original = make_record(
        "random_forest",
        "validation",
    )

    reproduced = dict(original)

    reproduced["metrics"] = {"f1": 0.9}

    with pytest.raises(
        ValueError,
        match="conflict",
    ):
        runner.verify_existing_record(
            original,
            reproduced,
        )
def test_frozen_selection_prevents_baseline_execution(
    tmp_path,
    monkeypatch,
):
    output_dir = tmp_path / "outputs" / "classification"
    output_dir.mkdir(parents=True)

    selection_path = output_dir / "selection.json"
    selection_content = b'{"frozen": true}'
    selection_path.write_bytes(selection_content)

    results_path = output_dir / "results.csv"
    original_results = b"experiment_id,model\nexisting,logistic_regression\n"
    results_path.write_bytes(original_results)

    monkeypatch.setattr(
        baseline_runner,
        "PROJECT_ROOT",
        tmp_path,
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Execution must stop before training or logging.")

    monkeypatch.setattr(baseline_runner, "train_model", unexpected_call)
    monkeypatch.setattr(baseline_runner, "evaluate_cv", unexpected_call)
    monkeypatch.setattr(baseline_runner, "evaluate_model", unexpected_call)
    monkeypatch.setattr(baseline_runner, "write_results", unexpected_call)

    with pytest.raises(PermissionError, match="selection is frozen"):
        baseline_runner.main()

    assert selection_path.read_bytes() == selection_content
    assert results_path.read_bytes() == original_results