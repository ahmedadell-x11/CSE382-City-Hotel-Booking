
"""Regression tuning, persistence and resumption tests.

All model fitting uses small synthetic partitions.
All experimental evidence is isolated in temporary directories.
"""

import json
import sys

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from sklearn.model_selection import ParameterGrid, ParameterSampler

from src.utils.config import load_config_for_tasks
from src.regression.models import get_model
from src.regression import baseline, evaluate, train, tune
from src.regression import tune_experiments as experiments
from src.tuning import search as shared_search


MODELS = ("ridge", "decision_tree", "random_forest")
SPLIT_HASH = "a" * 64


# ============================================================
# Test fixtures and helpers
# ============================================================


@pytest.fixture
def tuning_config(tmp_path):
    """Load the real project configuration with isolated paths."""

    config = load_config_for_tasks(["regression"])

    split_directory = tmp_path / "splits"
    split_directory.mkdir()

    config["split"]["directory"] = str(split_directory)
    config["paths"]["outputs"] = str(tmp_path / "outputs")
    config["evaluation"]["n_jobs"] = 1

    manifest = {"split_hash": SPLIT_HASH}

    (split_directory / "split_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return config


@pytest.fixture
def small_config(tuning_config):
    """Reduce computation only inside the synthetic tests."""

    config = deepcopy(tuning_config)

    settings = config["task_settings"]["regression"]

    settings["models"]["random_forest"]["n_estimators"] = 5

    settings["search_spaces"] = {
        "ridge": {
            "alpha": [0.1, 1.0],
            "fit_intercept": [True],
        },
        "decision_tree": {
            "max_depth": [2, 4],
            "min_samples_leaf": [1, 2],
        },
        "random_forest": {
            "n_estimators": [3, 5],
            "max_depth": [2, 4],
        },
    }

    config["evaluation"]["search_iterations"] = 2

    return config


@pytest.fixture
def synthetic_data(small_config, monkeypatch):
    """Replace disk-backed data access with canonical synthetic rows."""

    config = small_config

    settings = config["task_settings"]["regression"]

    rng = np.random.default_rng(42)

    def make_partition(start, count):

        index = pd.Index(
            range(start, start + count),
            name="row_id",
        )

        values = {
            name: rng.integers(
                1, 30, count
            ).astype(float)
            for name in settings["numeric_features"]
        }

        for name in settings["categorical_features"]:

            values[name] = np.where(
                np.arange(count) % 2,
                "A",
                "B",
            )

        X = pd.DataFrame(
            values,
            index=index,
        )

        y = pd.Series(
            50
            + 2 * X["LeadTime"]
            + rng.normal(0, 1, count),
            index=index,
            name="ADR",
        )

        return X, y

    partitions = {
        "train": make_partition(1000, 50),
        "validation": make_partition(2000, 20),
    }

    saved = {
        "train": pd.DataFrame({
            "row_id": partitions["train"][0].index.to_numpy(),
            "cv_fold": np.arange(50) % 5,
        }),
        "validation": pd.DataFrame({
            "row_id": partitions["validation"][0].index.to_numpy(),
        }),
        "manifest": {
            "split_hash": SPLIT_HASH,
        },
    }

    calls = []

    def get_data(task, split, config):

        assert task == "regression"

        assert split in partitions, (
            f"Forbidden partition access: {split}"
        )

        calls.append(split)

        return tuple(
            value.copy()
            for value in partitions[split]
        )

    def get_splits(config):
        return deepcopy(saved)

    for module in (tune, train, evaluate):

        monkeypatch.setattr(
            module,
            "get_task_data",
            get_data,
        )

    for module in (
        tune,
        evaluate,
        baseline,
        experiments,
        shared_search,
    ):

        monkeypatch.setattr(
            module,
            "load_splits",
            get_splits,
        )

    return {
        "partitions": partitions,
        "saved": saved,
        "calls": calls,
    }


def snapshot(directory):
    """Capture all file bytes and directory names."""

    if not directory.exists():
        return {}

    return {
        path.relative_to(directory).as_posix():
            None if path.is_dir() else path.read_bytes()
        for path in directory.rglob("*")
    }


def forbidden(*args, **kwargs):
    """Fail immediately if prohibited work is attempted."""

    pytest.fail("Unexpected experimental operation.")


def fake_search_result(model_name, config):
    """Construct simulated search evidence for persistence tests."""

    candidates = []

    for index, params in enumerate(
        experiments._expected_candidates(
            model_name,
            config,
        )
    ):

        score = float(index + 10)

        candidates.append({
            "params": deepcopy(params),
            "mean_score": score,
            "std_score": 0.0,
            "fold_scores": [score] * 5,
            "fit_seconds": 0.01,
            "status": "ok",
            "reason": None,
        })

    return {
        "best_params": deepcopy(
            candidates[0]["params"]
        ),
        "best_cv_score": candidates[0]["mean_score"],
        "search_space": deepcopy(
            config["task_settings"]["regression"][
                "search_spaces"
            ][model_name]
        ),
        "optimization_metric": "mae",
        "cv_results": candidates,
        "fit_seconds": 0.1,
    }


def fake_evaluation(model_name, search_result, config, saved):
    """Construct simulated evaluation evidence without fitting."""

    estimator = get_model(model_name, config)

    estimator.set_params(
        **search_result["best_params"]
    )

    scale = (
        "scaled"
        if model_name == "ridge"
        else "unscaled"
    )

    schema = config["project"]["schema_version"]

    def make_record(split, mae, mse):

        return {
            "experiment_id": (
                f"regression:{model_name}:tuned:"
                f"original:{split}:supervised"
            ),
            "task": "regression",
            "model": model_name,
            "configuration": "tuned",
            "representation": "original",
            "preprocessing": (
                f"schema_v{schema}:{scale}:sparse"
            ),
            "parameters": estimator.get_params(deep=False),
            "evaluation_split": split,
            "metrics": {
                "mae": mae,
                "mse": mse,
                "rmse": mse ** 0.5,
                "r2": 0.5,
            },
            "training_time": (
                0.2 if split == "cv" else 0.1
            ),
            "split_hash": SPLIT_HASH,
            "seed": 42,
            "sample_id": "supervised",
        }

    cv_record = make_record(
        "cv",
        search_result["best_cv_score"],
        150.0,
    )

    train_record = make_record(
        "train", 5.0, 36.0
    )

    validation_record = make_record(
        "validation", 11.0, 160.0
    )

    diagnostics = baseline._build_training_diagnostics(
        train_record,
        saved,
        config,
    )

    return {
        "records": [
            cv_record,
            validation_record,
        ],
        "training_diagnostics": diagnostics,
        "elapsed_seconds": 0.1,
    }


@pytest.fixture
def baseline_evidence(small_config, synthetic_data):
    """Generate real baseline evidence on small synthetic partitions."""

    result = baseline.run_all_baselines(
        small_config
    )

    assert len(result["records"]) == 6

    assert result["completed_models"] == list(MODELS)

    return result


@pytest.fixture
def simulated_execution(
    small_config,
    synthetic_data,
    baseline_evidence,
    monkeypatch,
):
    """Simulate expensive tuning while exercising real persistence."""

    def evaluate_fake(
        model_name,
        search_result,
        config,
    ):

        return fake_evaluation(
            model_name,
            search_result,
            config,
            synthetic_data["saved"],
        )

    search_mock = Mock(
        side_effect=fake_search_result
    )

    evaluation_mock = Mock(
        side_effect=evaluate_fake
    )

    monkeypatch.setattr(
        experiments,
        "tune_model",
        search_mock,
    )

    monkeypatch.setattr(
        experiments,
        "evaluate_tuned_model",
        evaluation_mock,
    )

    return search_mock, evaluation_mock


# ============================================================
# Official search configuration
# ============================================================


@pytest.mark.parametrize(
    "model_name,method,count",
    [
        ("ridge", "grid", 10),
        ("decision_tree", "random", 12),
        ("random_forest", "random", 12),
    ],
)
def test_official_search_budget(
    tuning_config,
    model_name,
    method,
    count,
):
    """Preserve the approved 10/12/12 candidate budgets."""

    config = tuning_config
    before = deepcopy(config)

    tune._validate_tuning_request(
        model_name,
        config,
    )

    space = tune._get_search_space(
        model_name,
        config,
    )

    assert tune.SEARCH_METHODS[model_name] == method

    assert all(
        parameter.startswith("model__")
        for parameter in space
    )

    assert tune._candidate_count(
        space,
        method,
        config,
    ) == count

    assert config["evaluation"]["search_iterations"] == 12

    assert config == before


@pytest.mark.parametrize("model_name", MODELS)
def test_candidate_reproducibility(
    tuning_config,
    model_name,
):
    """Verify deterministic candidate generation independently."""

    config = tuning_config

    space = config["task_settings"]["regression"][
        "search_spaces"
    ][model_name]

    if model_name == "ridge":

        expected = list(
            ParameterGrid(space)
        )

    else:

        expected = list(
            ParameterSampler(
                space,
                n_iter=12,
                random_state=42,
            )
        )

    first = experiments._expected_candidates(
        model_name,
        config,
    )

    second = experiments._expected_candidates(
        model_name,
        config,
    )

    assert first == second == expected

    assert len(first) == len({
        tuple(sorted(candidate.items()))
        for candidate in first
    })


@pytest.mark.parametrize(
    "invalid_space",
    [
        {},
        {"unknown_parameter": [1]},
        {"model__alpha": [1]},
        {"alpha": []},
        {"alpha": 1},
        {"alpha": [1, 1]},
        {"alpha": [float("nan")]},
        {"alpha": [float("inf")]},
        {"alpha": [{"invalid": 1}]},
    ],
)
def test_invalid_search_space(
    tuning_config,
    invalid_space,
):
    """Reject invalid or unsupported search-space definitions."""

    tuning_config["task_settings"]["regression"][
        "search_spaces"
    ]["ridge"] = invalid_space

    with pytest.raises(ValueError):

        tune._get_search_space(
            "ridge",
            tuning_config,
        )


def test_search_space_independent_copy(tuning_config):

    before = deepcopy(tuning_config)

    space = tune._get_search_space(
        "ridge",
        tuning_config,
    )

    space["model__alpha"].append(999)

    assert tuning_config == before


# ============================================================
# Experimental protection
# ============================================================


@pytest.mark.parametrize(
    "model_names",
    [
        "ridge",
        [],
        ["unknown"],
        ["RIDGE"],
        ["ridge", "ridge"],
        [42],
    ],
)
def test_invalid_model_requests(
    tuning_config,
    monkeypatch,
    model_names,
):

    monkeypatch.setattr(
        experiments,
        "load_splits",
        forbidden,
    )

    with pytest.raises(ValueError):

        experiments.run_tuned_experiments(
            tuning_config,
            model_names=model_names,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("search_iterations", 0),
        ("search_iterations", -1),
        ("search_iterations", True),
        ("search_iterations", 2.5),
        ("regression_selection_metric", "r2"),
        ("cv_folds", 4),
    ],
)
def test_invalid_tuning_configuration(
    tuning_config,
    monkeypatch,
    field,
    value,
):

    tuning_config["evaluation"][field] = value

    monkeypatch.setattr(
        tune,
        "load_splits",
        forbidden,
    )

    monkeypatch.setattr(
        tune,
        "get_task_data",
        forbidden,
    )

    with pytest.raises(ValueError):

        tune.tune_model(
            "ridge",
            tuning_config,
        )


def test_invalid_random_seed(
    tuning_config,
    monkeypatch,
):

    tuning_config["project"]["random_state"] = 17

    monkeypatch.setattr(
        tune,
        "load_splits",
        forbidden,
    )

    with pytest.raises(ValueError):

        tune.tune_model(
            "ridge",
            tuning_config,
        )


@pytest.mark.parametrize(
    "operation",
    ["search", "evaluation", "orchestration"],
)
def test_final_test_lock(
    tuning_config,
    monkeypatch,
    operation,
):

    tuning_config["evaluation"][
        "final_test_locked"
    ] = False

    monkeypatch.setattr(
        tune,
        "load_splits",
        forbidden,
    )

    monkeypatch.setattr(
        experiments,
        "load_splits",
        forbidden,
    )

    directory = experiments._output_directory(
        tuning_config
    )

    before = snapshot(directory)

    with pytest.raises(PermissionError):

        if operation == "search":

            tune.tune_model(
                "ridge",
                tuning_config,
            )

        elif operation == "evaluation":

            tune.evaluate_tuned_model(
                "ridge",
                {},
                tuning_config,
            )

        else:

            experiments.run_tuned_experiments(
                tuning_config
            )

    assert snapshot(directory) == before


@pytest.mark.parametrize(
    "selection_content",
    [
        '{"test_evaluated": false}',
        '{"test_evaluated": true}',
        "{invalid json",
        "",
    ],
)
def test_frozen_selection(
    tuning_config,
    monkeypatch,
    selection_content,
):

    directory = experiments._output_directory(
        tuning_config
    )

    directory.mkdir(parents=True)

    (directory / "selection.json").write_text(
        selection_content,
        encoding="utf-8",
    )

    before = snapshot(directory)

    monkeypatch.setattr(
        experiments,
        "load_splits",
        forbidden,
    )

    monkeypatch.setattr(
        tune,
        "load_splits",
        forbidden,
    )

    with pytest.raises(PermissionError):

        experiments.run_tuned_experiments(
            tuning_config
        )

    with pytest.raises(PermissionError):

        tune.tune_model(
            "ridge",
            tuning_config,
        )

    assert snapshot(directory) == before


def test_missing_baseline_rejected(
    small_config,
    synthetic_data,
    monkeypatch,
):

    monkeypatch.setattr(
        experiments,
        "tune_model",
        forbidden,
    )

    with pytest.raises(
        ValueError,
        match="Missing required baselines",
    ):

        experiments.run_tuned_experiments(
            small_config
        )

    assert synthetic_data["calls"] == []


# ============================================================
# Real synthetic search and evaluation
# ============================================================


@pytest.mark.parametrize("model_name", MODELS)
def test_real_synthetic_tuning(
    small_config,
    synthetic_data,
    model_name,
):

    config = small_config
    before = deepcopy(config)

    result = tune.tune_model(
        model_name,
        config,
    )

    assert len(result["cv_results"]) == 2

    assert result["optimization_metric"] == "mae"

    assert synthetic_data["calls"] == ["train"]

    successful = [
        candidate
        for candidate in result["cv_results"]
        if candidate["status"] == "ok"
    ]

    assert result["best_cv_score"] == pytest.approx(
        min(
            candidate["mean_score"]
            for candidate in successful
        )
    )

    assert [
        candidate["params"]
        for candidate in result["cv_results"]
    ] == experiments._expected_candidates(
        model_name,
        config,
    )

    evaluation = tune.evaluate_tuned_model(
        model_name,
        result,
        config,
    )

    records = evaluation["records"]

    assert len(records) == 2

    assert [
        record["evaluation_split"]
        for record in records
    ] == ["cv", "validation"]

    assert records[0]["metrics"]["mae"] == pytest.approx(
        result["best_cv_score"],
        rel=1e-9,
        abs=1e-8,
    )

    expected_model = get_model(
        model_name,
        config,
    ).set_params(
        **result["best_params"]
    )

    for record in records:

        assert record["configuration"] == "tuned"

        assert record["representation"] == "original"

        assert record["split_hash"] == SPLIT_HASH

        assert record["parameters"] == (
            expected_model.get_params(deep=False)
        )

        assert set(record["metrics"]) == {
            "mae",
            "mse",
            "rmse",
            "r2",
        }

        assert all(
            np.isfinite(value)
            for value in record["metrics"].values()
        )

    diagnostics = evaluation["training_diagnostics"]

    assert diagnostics["training_samples"] == 50

    assert diagnostics["validation_samples"] == 20

    assert diagnostics["final_test_locked"] is True

    assert diagnostics["training_result"][
        "training_time"
    ] == records[1]["training_time"]

    assert synthetic_data["calls"] == [
        "train",
        "train",
        "train",
        "train",
        "validation",
    ]

    assert config == before

    assert not experiments._output_directory(
        config
    ).exists()


# ============================================================
# Search winner validation
# ============================================================


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_metric",
        "invalid_parameter",
        "nonoptimal_score",
        "negative_runtime",
        "nonfinite_score",
        "missing_candidate",
        "invalid_status",
        "all_failed",
        "wrong_space",
    ],
)
def test_invalid_search_winner(
    tuning_config,
    monkeypatch,
    defect,
):

    config = tuning_config

    result = fake_search_result(
        "ridge",
        config,
    )

    if defect == "wrong_metric":

        result["optimization_metric"] = "r2"

    elif defect == "invalid_parameter":

        result["best_params"]["alpha"] = 999

    elif defect == "nonoptimal_score":

        result["best_cv_score"] += 10

    elif defect == "negative_runtime":

        result["fit_seconds"] = -1

    elif defect == "nonfinite_score":

        result["best_cv_score"] = float("nan")

    elif defect == "missing_candidate":

        result["cv_results"].pop()

    elif defect == "invalid_status":

        result["cv_results"][0]["status"] = "unknown"

    elif defect == "all_failed":

        for candidate in result["cv_results"]:

            candidate["status"] = "failed"

    elif defect == "wrong_space":

        result["search_space"]["alpha"] = [999]

    monkeypatch.setattr(
        tune,
        "load_splits",
        forbidden,
    )

    with pytest.raises(ValueError):

        tune.evaluate_tuned_model(
            "ridge",
            result,
            config,
        )


def test_cv_mae_mismatch_stops_full_training(
    small_config,
    synthetic_data,
    monkeypatch,
):

    result = tune.tune_model(
        "ridge",
        small_config,
    )

    real_evaluate_cv = tune.evaluate_cv

    def inconsistent_cv(*args, **kwargs):

        record = real_evaluate_cv(
            *args,
            **kwargs,
        )

        record["metrics"]["mae"] += 10

        return record

    monkeypatch.setattr(
        tune,
        "evaluate_cv",
        inconsistent_cv,
    )

    monkeypatch.setattr(
        tune,
        "train_model",
        forbidden,
    )

    with pytest.raises(
        ValueError,
        match="CV MAE does not match",
    ):

        tune.evaluate_tuned_model(
            "ridge",
            result,
            small_config,
        )


# ============================================================
# Search checkpoint persistence
# ============================================================


@pytest.mark.parametrize("model_name", MODELS)
def test_search_checkpoint_round_trip(
    tuning_config,
    model_name,
):

    config = tuning_config

    directory = experiments._output_directory(
        config
    )

    result = fake_search_result(
        model_name,
        config,
    )

    record = experiments._persist_search_checkpoint(
        model_name=model_name,
        search_result=result,
        existing_records=[],
        output_directory=directory,
        split_hash=SPLIT_HASH,
        config=config,
    )

    loaded = experiments._load_search_records(
        directory
    )

    assert loaded == [record]

    assert experiments._restore_search_result(
        loaded[0]
    ) == result

    assert not list(
        directory.glob(".search_stage_*")
    )


def test_search_checkpoint_preserves_previous_searches(
    tuning_config,
):

    config = tuning_config

    directory = experiments._output_directory(
        config
    )

    previous = []

    for model_name in MODELS:

        experiments._persist_search_checkpoint(
            model_name=model_name,
            search_result=fake_search_result(
                model_name,
                config,
            ),
            existing_records=previous,
            output_directory=directory,
            split_hash=SPLIT_HASH,
            config=config,
        )

        current = experiments._load_search_records(
            directory
        )

        assert len(current) == len(previous) + 1

        assert all(
            record in current
            for record in previous
        )

        previous = current

    assert len(previous) == 3


def test_duplicate_search_checkpoint_rejected(
    tuning_config,
):

    config = tuning_config

    directory = experiments._output_directory(
        config
    )

    result = fake_search_result(
        "ridge",
        config,
    )

    record = experiments._persist_search_checkpoint(
        model_name="ridge",
        search_result=result,
        existing_records=[],
        output_directory=directory,
        split_hash=SPLIT_HASH,
        config=config,
    )

    before = snapshot(directory)

    with pytest.raises(
        ValueError,
        match="already exists",
    ):

        experiments._persist_search_checkpoint(
            model_name="ridge",
            search_result=result,
            existing_records=[record],
            output_directory=directory,
            split_hash=SPLIT_HASH,
            config=config,
        )

    assert snapshot(directory) == before


def test_stale_search_snapshot_rejected(
    tuning_config,
):

    config = tuning_config

    directory = experiments._output_directory(
        config
    )

    experiments._persist_search_checkpoint(
        model_name="ridge",
        search_result=fake_search_result(
            "ridge",
            config,
        ),
        existing_records=[],
        output_directory=directory,
        split_hash=SPLIT_HASH,
        config=config,
    )

    before = snapshot(directory)

    with pytest.raises(
        RuntimeError,
        match="Search records changed",
    ):

        experiments._persist_search_checkpoint(
            model_name="decision_tree",
            search_result=fake_search_result(
                "decision_tree",
                config,
            ),
            existing_records=[],
            output_directory=directory,
            split_hash=SPLIT_HASH,
            config=config,
        )

    assert snapshot(directory) == before


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_hash",
        "wrong_method",
        "reordered_candidates",
        "negative_fit_time",
        "invalid_fold_score",
        "duplicate_record",
        "different_budget",
    ],
)
def test_incompatible_search_evidence(
    tuning_config,
    defect,
):

    config = tuning_config

    record = experiments._build_search_record(
        "decision_tree",
        fake_search_result(
            "decision_tree",
            config,
        ),
        SPLIT_HASH,
    )

    records = [record]

    if defect == "wrong_hash":

        record["split_hash"] = "b" * 64

    elif defect == "wrong_method":

        record["method"] = "grid"

    elif defect == "reordered_candidates":

        record["candidates"].reverse()

    elif defect == "negative_fit_time":

        record["candidates"][0]["fit_seconds"] = -1

    elif defect == "invalid_fold_score":

        record["candidates"][0]["fold_scores"][0] = -10

    elif defect == "duplicate_record":

        records.append(deepcopy(record))

    elif defect == "different_budget":

        config["evaluation"]["search_iterations"] = 6

    with pytest.raises(ValueError):

        experiments._validate_search_records(
            records,
            config,
            SPLIT_HASH,
        )


# ============================================================
# Complete experiment execution and resumption
# ============================================================


def test_real_end_to_end_tuning_persistence(
    small_config,
    synthetic_data,
    baseline_evidence,
):

    config = small_config
    before = deepcopy(config)

    output = experiments._output_directory(
        config
    )

    result = experiments.run_tuned_experiments(
        config
    )

    assert result["executed_models"] == list(MODELS)

    assert result["executed_searches"] == list(MODELS)

    assert result["completed_models"] == list(MODELS)

    assert len(result["records"]) == 12

    assert len(result["search_records"]) == 3

    assert all(
        record in result["records"]
        for record in baseline_evidence["records"]
    )

    for name in MODELS:

        assert experiments._tuned_diagnostics_path(
            output,
            name,
        ).exists()

    assert "test" not in synthetic_data["calls"]

    assert "train_validation" not in synthetic_data["calls"]

    assert config == before


def test_search_level_resumption(
    small_config,
    simulated_execution,
    monkeypatch,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    search_mock, evaluation_mock = simulated_execution

    baseline_csv = (
        output / "results.csv"
    ).read_bytes()

    with monkeypatch.context() as patcher:

        patcher.setattr(
            experiments,
            "evaluate_tuned_model",
            Mock(
                side_effect=RuntimeError(
                    "Simulated interruption"
                )
            ),
        )

        with pytest.raises(
            RuntimeError,
            match="Simulated interruption",
        ):

            experiments.run_tuned_experiments(
                config,
                model_names=["ridge"],
            )

    search_mock.assert_called_once()

    assert (
        output / "results.csv"
    ).read_bytes() == baseline_csv

    checkpoint = (
        output / "search_results.json"
    ).read_bytes()

    monkeypatch.setattr(
        experiments,
        "tune_model",
        forbidden,
    )

    result = experiments.run_tuned_experiments(
        config,
        model_names=["ridge"],
    )

    evaluation_mock.assert_called_once()

    assert result["reused_searches"] == ["ridge"]

    assert result["executed_searches"] == []

    assert result["completed_models"] == ["ridge"]

    assert len(result["records"]) == 8

    assert (
        output / "search_results.json"
    ).read_bytes() == checkpoint


def test_completed_models_not_repeated(
    small_config,
    simulated_execution,
    monkeypatch,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    first = experiments.run_tuned_experiments(
        config
    )

    before = snapshot(output)

    for operation in (
        "tune_model",
        "evaluate_tuned_model",
        "_persist_search_checkpoint",
        "_persist_tuned_evaluation",
    ):

        monkeypatch.setattr(
            experiments,
            operation,
            forbidden,
        )

    second = experiments.run_tuned_experiments(
        config
    )

    assert second["executed_models"] == []

    assert second["skipped_models"] == list(MODELS)

    assert second["records"] == first["records"]

    assert second["search_records"] == first["search_records"]

    assert snapshot(output) == before


def test_canonical_model_execution_order(
    small_config,
    simulated_execution,
):

    result = experiments.run_tuned_experiments(
        small_config,
        model_names=[
            "random_forest",
            "decision_tree",
        ],
    )

    assert result["executed_models"] == [
        "decision_tree",
        "random_forest",
    ]

    assert len(result["records"]) == 10


# ============================================================
# Preservation of unrelated experimental evidence
# ============================================================


def test_pca_evidence_preserved(
    small_config,
    baseline_evidence,
    simulated_execution,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    existing = deepcopy(
        baseline_evidence["records"]
    )

    pca_records = []

    for record in existing:

        if record["model"] != "ridge":
            continue

        pca = deepcopy(record)

        pca["representation"] = "pca"

        pca["preprocessing"] = "schema_v1:scaled:dense"

        pca["experiment_id"] = (
            "regression:ridge:baseline:pca:"
            f"{record['evaluation_split']}:supervised"
        )

        pca_records.append(pca)

    experiments.write_results(
        "regression",
        existing + pca_records,
        config,
    )

    # Simulated compatible PCA search evidence.
    pca_search = experiments._build_search_record(
        "ridge",
        fake_search_result("ridge", config),
        SPLIT_HASH,
    )

    pca_search["representation"] = "pca"

    experiments.write_search_results(
        "regression",
        [pca_search],
        config,
    )

    unrelated = output / "pca_diagnostics.json"

    unrelated.write_text(
        '{"preserve": true}',
        encoding="utf-8",
    )

    protected = {
        name: content
        for name, content in snapshot(output).items()
        if name not in {
            "results.csv",
            "search_results.json",
        }
    }

    result = experiments.run_tuned_experiments(
        config,
        model_names=["ridge"],
    )

    assert len(result["records"]) == 10

    assert len(result["search_records"]) == 2

    assert all(
        record in result["records"]
        for record in existing + pca_records
    )

    assert pca_search in result["search_records"]

    after = snapshot(output)

    for name, content in protected.items():

        assert after[name] == content


# ============================================================
# Corrupted or incomplete tuned evidence
# ============================================================


@pytest.mark.parametrize(
    "defect",
    [
        "missing_diagnostics",
        "missing_validation",
        "missing_search",
        "wrong_split_hash",
        "wrong_sample_count",
        "wrong_runtime",
        "wrong_parameters",
        "wrong_cv_mae",
        "negative_metric",
    ],
)
def test_corrupted_tuned_evidence_rejected(
    small_config,
    simulated_execution,
    monkeypatch,
    defect,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    experiments.run_tuned_experiments(
        config,
        model_names=["ridge"],
    )

    diagnostics_path = experiments._tuned_diagnostics_path(
        output,
        "ridge",
    )

    if defect == "missing_diagnostics":

        diagnostics_path.unlink()

    elif defect == "missing_search":

        (output / "search_results.json").unlink()

    elif defect in {
        "missing_validation",
        "wrong_cv_mae",
        "negative_metric",
    }:

        records = experiments._load_existing_records(
            output
        )

        if defect == "missing_validation":

            records = [
                record
                for record in records
                if record["experiment_id"] != (
                    "regression:ridge:tuned:"
                    "original:validation:supervised"
                )
            ]

        else:

            target = next(
                record
                for record in records
                if record["experiment_id"] == (
                    "regression:ridge:tuned:"
                    "original:cv:supervised"
                )
            )

            if defect == "wrong_cv_mae":

                target["metrics"]["mae"] += 10

            else:

                target["metrics"]["mse"] = -1

        experiments.write_results(
            "regression",
            records,
            config,
        )

    else:

        diagnostics = json.loads(
            diagnostics_path.read_text(
                encoding="utf-8"
            )
        )

        train_record = diagnostics["training_result"]

        if defect == "wrong_split_hash":

            train_record["split_hash"] = "b" * 64

        elif defect == "wrong_sample_count":

            diagnostics["training_samples"] += 1

        elif defect == "wrong_runtime":

            train_record["training_time"] += 10

        elif defect == "wrong_parameters":

            train_record["parameters"]["alpha"] = 999

        diagnostics_path.write_text(
            json.dumps(diagnostics),
            encoding="utf-8",
        )

    before = snapshot(output)

    monkeypatch.setattr(
        experiments,
        "tune_model",
        forbidden,
    )

    monkeypatch.setattr(
        experiments,
        "evaluate_tuned_model",
        forbidden,
    )

    with pytest.raises(ValueError):

        experiments.run_tuned_experiments(
            config
        )

    assert snapshot(output) == before


def test_existing_final_test_evidence_protected(
    small_config,
    baseline_evidence,
    monkeypatch,
):

    config = small_config

    records = deepcopy(
        baseline_evidence["records"]
    )

    protected = deepcopy(records[0])

    protected["evaluation_split"] = "test"

    protected["experiment_id"] = (
        f"regression:{protected['model']}:baseline:"
        "original:test:supervised"
    )

    records.append(protected)

    experiments.write_results(
        "regression",
        records,
        config,
    )

    output = experiments._output_directory(
        config
    )

    before = snapshot(output)

    monkeypatch.setattr(
        experiments,
        "tune_model",
        forbidden,
    )

    with pytest.raises(PermissionError):

        experiments.run_tuned_experiments(
            config
        )

    assert snapshot(output) == before


# ============================================================
# Publication failure and rollback
# ============================================================


def test_search_publication_failure(
    tuning_config,
    monkeypatch,
):

    config = tuning_config

    output = experiments._output_directory(
        config
    )

    first = experiments._persist_search_checkpoint(
        model_name="ridge",
        search_result=fake_search_result(
            "ridge",
            config,
        ),
        existing_records=[],
        output_directory=output,
        split_hash=SPLIT_HASH,
        config=config,
    )

    before = snapshot(output)

    real_replace = Path.replace

    def failing_replace(source, destination):

        destination = Path(destination)

        if destination == output / "search_results.json":

            raise OSError(
                "Simulated search publication failure"
            )

        return real_replace(
            source,
            destination,
        )

    monkeypatch.setattr(
        Path,
        "replace",
        failing_replace,
    )

    with pytest.raises(
        OSError,
        match="Simulated search publication failure",
    ):

        experiments._persist_search_checkpoint(
            model_name="decision_tree",
            search_result=fake_search_result(
                "decision_tree",
                config,
            ),
            existing_records=[first],
            output_directory=output,
            split_hash=SPLIT_HASH,
            config=config,
        )

    assert snapshot(output) == before


@pytest.mark.parametrize(
    "failure_stage",
    ["staging", "csv_replacement"],
)
def test_tuned_publication_rollback(
    small_config,
    simulated_execution,
    monkeypatch,
    failure_stage,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    # Publish the search first so its preservation can be checked.
    experiments.get_or_run_search(
        "ridge",
        config,
    )

    before = snapshot(output)

    diagnostics_path = experiments._tuned_diagnostics_path(
        output,
        "ridge",
    )

    real_replace = Path.replace

    real_writer = experiments.write_results

    def failing_replace(source, destination):

        destination = Path(destination)

        if destination == output / "results.csv":

            assert diagnostics_path.exists()

            raise OSError(
                "Simulated CSV publication failure"
            )

        return real_replace(
            source,
            destination,
        )

    def failing_writer(task, records, config):

        if ".tuned_stage_" in config["paths"]["outputs"]:

            raise OSError(
                "Simulated staging failure"
            )

        return real_writer(
            task,
            records,
            config,
        )

    with monkeypatch.context() as patcher:

        if failure_stage == "staging":

            patcher.setattr(
                experiments,
                "write_results",
                failing_writer,
            )

        else:

            patcher.setattr(
                Path,
                "replace",
                failing_replace,
            )

        with pytest.raises(
            OSError,
            match="Simulated",
        ):

            experiments.run_tuned_experiments(
                config,
                model_names=["ridge"],
            )

    assert snapshot(output) == before

    assert not diagnostics_path.exists()

    assert not list(
        output.glob(".tuned_stage_*")
    )

    monkeypatch.setattr(
        experiments,
        "tune_model",
        forbidden,
    )

    recovered = experiments.run_tuned_experiments(
        config,
        model_names=["ridge"],
    )

    assert recovered["reused_searches"] == ["ridge"]

    assert recovered["completed_models"] == ["ridge"]

    assert len(recovered["records"]) == 8


def test_stale_evaluation_snapshot_rejected(
    small_config,
    synthetic_data,
    simulated_execution,
):

    config = small_config

    output = experiments._output_directory(
        config
    )

    search = experiments.get_or_run_search(
        "ridge",
        config,
    )

    stale_records = experiments._load_existing_records(
        output
    )

    updated = deepcopy(stale_records)

    pca = deepcopy(updated[0])

    pca["representation"] = "pca"

    pca["preprocessing"] = "schema_v1:scaled:dense"

    pca["experiment_id"] = (
        f"regression:{pca['model']}:baseline:"
        f"pca:{pca['evaluation_split']}:supervised"
    )

    updated.append(pca)

    experiments.write_results(
        "regression",
        updated,
        config,
    )

    before = snapshot(output)

    evaluation = fake_evaluation(
        "ridge",
        search["search_result"],
        config,
        synthetic_data["saved"],
    )

    with pytest.raises(
        RuntimeError,
        match="Existing evaluation records changed",
    ):

        experiments._persist_tuned_evaluation(
            model_name="ridge",
            evaluation=evaluation,
            search_record=search["search_record"],
            existing_records=stale_records,
            existing_searches=experiments._load_search_records(
                output
            ),
            output_directory=output,
            saved_splits=synthetic_data["saved"],
            config=config,
        )

    assert snapshot(output) == before


# ============================================================
# Command-line interface
# ============================================================


@pytest.mark.parametrize(
    "argument,expected",
    [
        ("ridge", ["ridge"]),
        ("decision_tree", ["decision_tree"]),
        ("random_forest", ["random_forest"]),
        ("all", None),
    ],
)
def test_cli_model_dispatch(
    tuning_config,
    monkeypatch,
    argument,
    expected,
):

    runner = Mock()

    monkeypatch.setattr(
        experiments,
        "load_config_for_tasks",
        lambda tasks: tuning_config,
    )

    monkeypatch.setattr(
        experiments,
        "run_tuned_experiments",
        runner,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tune_experiments.py",
            "--model",
            argument,
        ],
    )

    experiments.main()

    runner.assert_called_once_with(
        tuning_config,
        model_names=expected,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--model", "unknown"],
    ],
)
def test_cli_requires_valid_explicit_model(
    monkeypatch,
    arguments,
):

    monkeypatch.setattr(
        sys,
        "argv",
        ["tune_experiments.py", *arguments],
    )

    monkeypatch.setattr(
        experiments,
        "run_tuned_experiments",
        forbidden,
    )

    with pytest.raises(SystemExit) as error:

        experiments.main()

    assert error.value.code == 2
