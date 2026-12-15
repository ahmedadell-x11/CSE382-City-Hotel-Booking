
"""Regression tests using synthetic canonical partitions and temporary outputs."""

import csv
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit
from sklearn.base import clone

from src.preprocessing.pipelines import build_model_pipeline
from src.regression import baseline, evaluate, train, visualize
from src.regression.models import get_model
from src.utils.config import load_config_for_tasks


@pytest.fixture
def regression_config(tmp_path):
    """Use the real feature schema with isolated test directories."""
    config = load_config_for_tasks(["regression"])

    split_directory = tmp_path / "splits"
    split_directory.mkdir(parents=True, exist_ok=True)

    config["split"]["directory"] = str(split_directory)
    config["paths"]["outputs"] = str(tmp_path)
    config["evaluation"]["n_jobs"] = 1

    return config


@pytest.fixture
def synthetic_data(regression_config, monkeypatch, tmp_path):
    """Replace disk-backed data access, not preprocessing or estimators."""
    config = regression_config
    settings = config["task_settings"]["regression"]
    rng = np.random.default_rng(42)

    def make_partition(start, count, shift):
        index = pd.Index(range(start, start + count), name="row_id")
        values = {
            name: rng.integers(1, 30, count).astype(float)
            for name in settings["numeric_features"]
        }
        values["LeadTime"] += shift
        for name in settings["categorical_features"]:
            values[name] = np.where(np.arange(count) % 2, "A", "B")
        X = pd.DataFrame(values, index=index)
        y = pd.Series(
            40 + 2 * X["LeadTime"] + rng.normal(0, 3, count),
            index=index,
            name="ADR",
        )
        X.iloc[0, 0] = np.nan
        return X, y

    partitions = {
        "train": make_partition(1000, 100, 0),
        "validation": make_partition(2000, 25, 100),
    }

    X, _ = partitions["train"]

    saved = {
        "train": pd.DataFrame({
            "row_id": X.index.to_numpy(),
            "cv_fold": np.arange(len(X)) % 5,
        }),
        "validation": pd.DataFrame({
            "row_id": partitions["validation"][0].index.to_numpy(),
        }),
        "manifest": {"split_hash": "a" * 64},
    }

    # Persist the synthetic identity for the strict experiment logger.
    split_directory = tmp_path / "splits"

    assert config["split"]["directory"] == str(split_directory)

    manifest_path = split_directory / "split_manifest.json"

    manifest_path.write_text(
        json.dumps(saved["manifest"], indent=2) + "\n",
        encoding="utf-8",
    )

    calls = []

    def get_data(task, split, config):
        assert task == "regression"
        assert split in partitions, f"Unexpected data access: {split}"
        calls.append(split)
        return tuple(value.copy() for value in partitions[split])

    def get_splits(config):
        return deepcopy(saved)

    for module in (train, evaluate, visualize):
        monkeypatch.setattr(module, "get_task_data", get_data)

    for module in (baseline, evaluate, visualize):
        monkeypatch.setattr(module, "load_splits", get_splits)

    return partitions, saved, calls


def fresh_pipeline(config):
    return build_model_pipeline(
        task="regression", estimator=get_model("ridge", config),
        config=config, scale_numeric=True, dense_output=False,
    )


def independent_metrics(y, predictions):
    actual = np.asarray(y, dtype=float)
    error = actual - np.asarray(predictions, dtype=float)
    mse = np.mean(error ** 2)
    return {
        "mae": np.mean(np.abs(error)),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": 1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2),
    }


def test_model_constructor(regression_config):
    config = regression_config
    original = deepcopy(config)
    a = get_model("ridge", config)
    b = get_model("ridge", config)
    assert isinstance(a, Ridge)
    assert a is not b
    assert a.alpha == config["task_settings"]["regression"]["models"]["ridge"]["alpha"]
    assert a.fit_intercept is True
    assert not hasattr(a, "coef_")
    assert config == original


@pytest.mark.parametrize("name", ["unknown", "RIDGE", ""])
def test_unknown_model_rejected(regression_config, name):
    with pytest.raises(ValueError, match="Unsupported regression model"):
        get_model(name, regression_config)


def test_missing_model_configuration(regression_config):
    del regression_config["task_settings"]["regression"]["models"]["ridge"]
    with pytest.raises(ValueError, match="Missing regression configuration"):
        get_model("ridge", regression_config)


def test_training_pipeline(regression_config, synthetic_data):
    config = regression_config
    original = deepcopy(config)
    partitions, _, calls = synthetic_data
    X, y = partitions["train"]
    pipeline = train.train_model("ridge", config, params={"alpha": 10.0})
    assert list(pipeline.named_steps) == ["preprocess", "model"]
    assert pipeline.named_steps["model"].alpha == 10.0
    assert np.isfinite(pipeline.fit_seconds_) and pipeline.fit_seconds_ >= 0
    assert np.isfinite(pipeline.predict(X)).all()
    numeric = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    columns = config["task_settings"]["regression"]["numeric_features"]
    raw = X[columns].to_numpy()
    medians = np.nanmedian(raw, axis=0)
    imputed = np.where(np.isnan(raw), medians, raw)
    np.testing.assert_allclose(numeric.named_steps["imputer"].statistics_, medians)
    np.testing.assert_allclose(numeric.named_steps["scaler"].mean_, imputed.mean(axis=0))
    assert calls == ["train"]
    assert config == original


@pytest.mark.parametrize("split", ["validation", "test", "unknown"])
def test_invalid_training_split(regression_config, synthetic_data, split):
    with pytest.raises(ValueError, match="Invalid regression training split"):
        train.train_model("ridge", regression_config, split=split)
    assert synthetic_data[2] == []


def test_combined_training_locked(regression_config, synthetic_data):
    with pytest.raises(PermissionError):
        train.train_model("ridge", regression_config, split="train_validation")
    assert synthetic_data[2] == []


@pytest.mark.parametrize("params", [[], {"model__alpha": 2}, {1: 2}, {"unknown": 1}])
def test_invalid_training_parameters(regression_config, synthetic_data, params):
    with pytest.raises(ValueError):
        train.train_model("ridge", regression_config, params=params)
    assert synthetic_data[2] == []


def test_cv_matches_independent_folds(regression_config, synthetic_data):
    config = regression_config
    partitions, saved, calls = synthetic_data
    X, y = partitions["train"]
    pipeline = fresh_pipeline(config)
    record = evaluate.evaluate_cv(pipeline, "ridge", config)
    expected = []
    for fit, held_out in PredefinedSplit(saved["train"]["cv_fold"]).split():
        fitted = clone(pipeline).fit(X.iloc[fit], y.iloc[fit])
        expected.append(independent_metrics(y.iloc[held_out], fitted.predict(X.iloc[held_out])))
    for key in record["metrics"]:
        assert record["metrics"][key] == pytest.approx(
            np.mean([m[key] for m in expected]), rel=1e-9, abs=1e-8
        )
    assert record["experiment_id"] == "regression:ridge:baseline:original:cv:supervised"
    assert record["split_hash"] == saved["manifest"]["split_hash"]
    assert record["preprocessing"] == "schema_v1:scaled:sparse"
    assert record["training_time"] >= 0
    assert not hasattr(pipeline.named_steps["model"], "coef_")
    assert calls == ["train"]


@pytest.mark.parametrize("defect", ["row_order", "fold", "target_order"])
def test_invalid_cv_partitions(regression_config, synthetic_data, defect):
    partitions, saved, _ = synthetic_data
    if defect == "row_order":
        saved["train"] = saved["train"].iloc[::-1]
    elif defect == "fold":
        saved["train"]["cv_fold"] = 0
    else:
        X, y = partitions["train"]
        partitions["train"] = X, y.iloc[::-1]
    with pytest.raises(ValueError):
        evaluate.evaluate_cv(fresh_pipeline(regression_config), "ridge", regression_config)


def test_validation_metrics_without_refit(regression_config, synthetic_data, monkeypatch):
    config = regression_config
    pipeline = train.train_model("ridge", config)
    X, y = synthetic_data[0]["validation"]
    expected = independent_metrics(y, pipeline.predict(X))
    coefficients = pipeline.named_steps["model"].coef_.copy()

    def forbidden_fit(*args, **kwargs):
        pytest.fail("Evaluation must not fit the pipeline")

    monkeypatch.setattr(pipeline, "fit", forbidden_fit)
    record = evaluate.evaluate_model(
        pipeline, "ridge", config,
        configuration="baseline", split="validation"
    )
    assert record["metrics"] == pytest.approx(expected)
    assert record["experiment_id"] == "regression:ridge:baseline:original:validation:supervised"
    assert record["training_time"] == pipeline.fit_seconds_
    np.testing.assert_array_equal(pipeline.named_steps["model"].coef_, coefficients)
    assert synthetic_data[2] == ["train", "validation"]


def test_unfitted_evaluation_rejected(regression_config, synthetic_data):
    with pytest.raises(NotFittedError):
        evaluate.evaluate_model(
            fresh_pipeline(regression_config), "ridge", regression_config,
            configuration="baseline", split="validation"
        )
    assert synthetic_data[2] == []


def test_locked_test_evaluation(regression_config, synthetic_data):
    with pytest.raises(PermissionError):
        evaluate.evaluate_model(
            fresh_pipeline(regression_config), "ridge", regression_config,
            configuration="baseline", split="test"
        )
    assert synthetic_data[2] == []


@pytest.mark.parametrize(
    "kwargs",
    [{"configuration": "invalid"}, {"representation": "lda"}, {"representation": "pca"}]
)
def test_invalid_cv_identifiers(regression_config, synthetic_data, kwargs):
    with pytest.raises(ValueError):
        evaluate.evaluate_cv(
            fresh_pipeline(regression_config), "ridge", regression_config, **kwargs
        )
    assert synthetic_data[2] == []


def test_baseline_parameter_mismatch(regression_config, synthetic_data):
    pipeline = fresh_pipeline(regression_config).set_params(model__alpha=10.0)
    with pytest.raises(ValueError, match="Baseline parameters"):
        evaluate.evaluate_cv(pipeline, "ridge", regression_config)
    assert synthetic_data[2] == []


@pytest.mark.parametrize("operation", ["cv", "baseline", "visualize"])
def test_development_operations_require_lock(
    regression_config, synthetic_data, tmp_path, operation
):
    config = regression_config
    config["evaluation"]["final_test_locked"] = False

    # The fixture already contains an isolated split manifest.
    # Capture the existing directories and files before the operation.
    before = {
        path.relative_to(tmp_path).as_posix():
        None if path.is_dir() else path.read_bytes()
        for path in tmp_path.rglob("*")
    }

    with pytest.raises(PermissionError):
        if operation == "cv":
            evaluate.evaluate_cv(fresh_pipeline(config), "ridge", config)
        elif operation == "baseline":
            baseline.run_baseline(config)
        else:
            visualize.generate_diagnostics(config)

    assert synthetic_data[2] == []

    # A blocked operation must not create, remove, or modify files.
    after = {
        path.relative_to(tmp_path).as_posix():
        None if path.is_dir() else path.read_bytes()
        for path in tmp_path.rglob("*")
    }

    assert after == before
    assert not (tmp_path / "regression").exists()


def test_baseline_persistence_and_repeat(regression_config, synthetic_data, tmp_path):
    config = regression_config
    original = deepcopy(config)
    directory = tmp_path / "regression"
    first = baseline.run_baseline(config)
    second = baseline.run_baseline(config)

    with (directory / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert {r["evaluation_split"] for r in rows} == {"cv", "validation"}

    expected = {r["experiment_id"]: r for r in second["records"]}

    for row in rows:
        record = expected[row["experiment_id"]]
        assert json.loads(row["metrics"]) == record["metrics"]
        assert json.loads(row["parameters"]) == record["parameters"]
        assert row["split_hash"] == "a" * 64

    assert [r["metrics"] for r in first["records"]] == [
        r["metrics"] for r in second["records"]
    ]

    diagnostics = json.loads(
        (directory / "training_diagnostics.json").read_text(encoding="utf-8")
    )

    assert diagnostics == second["training_diagnostics"]
    assert diagnostics["training_result"]["evaluation_split"] == "train"
    assert diagnostics["training_samples"] == 100
    assert diagnostics["validation_samples"] == 25
    assert diagnostics["final_test_locked"] is True
    assert config == original


def test_baseline_refuses_other_experiments(regression_config, synthetic_data, tmp_path):
    directory = tmp_path / "regression"
    directory.mkdir()
    path = directory / "results.csv"

    path.write_text(
        "experiment_id\nregression:ridge:tuned:original:cv:supervised\n",
        encoding="utf-8"
    )

    before = path.read_bytes()

    with pytest.raises(ValueError, match="overwrite other experiments"):
        baseline.run_baseline(regression_config)

    assert path.read_bytes() == before
    assert synthetic_data[2] == []
    assert not (directory / "training_diagnostics.json").exists()


@pytest.mark.parametrize(
    "selection_content",
    [
        '{"test_evaluated": false}\n',
        '{"test_evaluated": true}\n',
        "{invalid json",
        "",
    ],
    ids=[
        "frozen-before-test",
        "frozen-after-test",
        "malformed-selection",
        "empty-selection",
    ],
)
def test_baseline_refuses_frozen_selection(
    regression_config,
    synthetic_data,
    tmp_path,
    monkeypatch,
    selection_content,
):
    """A frozen selection must protect all existing regression evidence."""

    config = regression_config
    original_config = deepcopy(config)

    directory = tmp_path / "regression"
    directory.mkdir()

    selection_path = directory / "selection.json"
    selection_path.write_text(
        selection_content,
        encoding="utf-8",
    )

    # Simulate existing baseline evidence.
    results_path = directory / "results.csv"
    results_path.write_text(
        "experiment_id\n"
        "regression:ridge:baseline:original:cv:supervised\n"
        "regression:ridge:baseline:original:validation:supervised\n",
        encoding="utf-8",
    )

    diagnostics_path = directory / "training_diagnostics.json"
    diagnostics_path.write_text(
        '{"purpose": "training_diagnostics_only"}\n',
        encoding="utf-8",
    )

    residuals_path = directory / "residual_diagnostics.json"
    residuals_path.write_text(
        '{"final_test_locked": true}\n',
        encoding="utf-8",
    )

    # Capture all existing directories and file contents.
    before = {
        path.relative_to(tmp_path).as_posix():
        None if path.is_dir() else path.read_bytes()
        for path in tmp_path.rglob("*")
    }

    def forbidden_operation(*args, **kwargs):
        pytest.fail(
            "Frozen selection must prevent data loading, "
            "model fitting and result writing."
        )

    # Ensure rejection occurs before any experimental work.
    for name in (
        "load_splits",
        "build_model_pipeline",
        "get_model",
        "evaluate_cv",
        "train_model",
        "evaluate_model",
        "write_results",
    ):
        monkeypatch.setattr(
            baseline,
            name,
            forbidden_operation,
        )

    with pytest.raises(
        PermissionError,
        match="Regression selection is frozen",
    ):
        baseline.run_baseline(config)

    after = {
        path.relative_to(tmp_path).as_posix():
        None if path.is_dir() else path.read_bytes()
        for path in tmp_path.rglob("*")
    }

    # Existing experimental evidence must remain unchanged.
    assert after == before
    assert synthetic_data[2] == []
    assert config == original_config


def test_residual_summary():
    result = visualize._summarize_residuals(
        [10, 20, 30], [12, 18, 33], "synthetic"
    )

    assert result["metrics"]["mae"] == pytest.approx(7 / 3)
    assert result["metrics"]["mse"] == pytest.approx(17 / 3)
    assert result["residual_statistics"]["mean"] == pytest.approx(-1)

    extreme = result["extreme_error_analysis"]

    assert extreme["top_1_percent_count"] == 1
    assert extreme["top_1_percent_squared_error_share"] == pytest.approx(900 / 17)
    assert extreme["largest_error_residual"] == -3
    assert extreme["negative_predictions"] == 0


def test_zero_residuals():
    result = visualize._summarize_residuals([1, 2, 3], [1, 2, 3], "perfect")
    assert result["metrics"]["rmse"] == 0
    assert result["extreme_error_analysis"]["top_1_percent_squared_error_share"] == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_visualization_integration(
    regression_config, synthetic_data, tmp_path, monkeypatch, workers
):
    config = regression_config
    config["evaluation"]["n_jobs"] = workers
    original = deepcopy(config)
    real_cross_validate = visualize.cross_validate
    cv_calls = []

    def observed_cross_validate(*args, **kwargs):
        cv_calls.append((kwargs["n_jobs"], kwargs["return_estimator"]))
        return real_cross_validate(*args, **kwargs)

    monkeypatch.setattr(visualize, "cross_validate", observed_cross_validate)

    baseline_result = baseline.run_baseline(config)
    directory = tmp_path / "regression"

    official_paths = [
        directory / "results.csv",
        directory / "training_diagnostics.json",
    ]

    before = [p.read_bytes() for p in official_paths]

    result = visualize.generate_diagnostics(config)

    assert cv_calls == [(workers, True)]

    expected = {
        r["evaluation_split"]: r["metrics"]
        for r in baseline_result["records"]
    }

    assert result["cv_mean_metrics"] == pytest.approx(
        expected["cv"], rel=1e-9, abs=1e-8
    )

    assert result["validation"]["metrics"] == pytest.approx(
        expected["validation"]
    )

    assert result["training"]["metrics"] == pytest.approx(
        baseline_result["training_diagnostics"]["training_result"]["metrics"]
    )

    assert [r["fold"] for r in result["cv_folds"]] == list(range(5))

    assert all(
        r["samples"] == 20 and r["fit_samples"] == 80
        for r in result["cv_folds"]
    )

    assert json.loads(
        (directory / "residual_diagnostics.json").read_text(encoding="utf-8")
    ) == result

    for name in (
        "actual_vs_predicted",
        "residuals",
        "residual_distribution",
        "adr_distribution",
        "cv_fold_metrics",
    ):
        with Image.open(directory / f"{name}.png") as image:
            assert image.format == "PNG"
            assert image.width >= 1000 and image.height >= 800
            image.verify()

    assert [p.read_bytes() for p in official_paths] == before
    assert result["final_test_locked"] is True
    assert config == original
