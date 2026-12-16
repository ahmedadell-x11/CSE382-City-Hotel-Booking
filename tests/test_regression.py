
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
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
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



# ============================================================
# Milestone 2: Decision Tree Regression
# ============================================================


def fresh_decision_tree_pipeline(config):
    """Construct an unfitted original-feature Decision Tree pipeline."""

    return build_model_pipeline(
        task="regression",
        estimator=get_model("decision_tree", config),
        config=config,
        scale_numeric=False,
        dense_output=False,
    )


def test_decision_tree_constructor(regression_config):
    """Verify configuration-driven construction and fresh instances."""

    config = regression_config
    original = deepcopy(config)

    first = get_model("decision_tree", config)
    second = get_model("decision_tree", config)

    assert isinstance(first, DecisionTreeRegressor)
    assert first is not second

    configured = config["task_settings"]["regression"]["models"][
        "decision_tree"
    ]

    for name, value in configured.items():
        assert first.get_params(deep=False)[name] == value

    assert first.random_state == 42
    assert first.max_depth is None
    assert not hasattr(first, "tree_")
    assert config == original


def test_decision_tree_missing_configuration(regression_config):
    """Reject construction when model configuration is missing."""

    del regression_config["task_settings"]["regression"]["models"][
        "decision_tree"
    ]

    with pytest.raises(
        ValueError,
        match="Missing regression configuration",
    ):
        get_model("decision_tree", regression_config)


def test_decision_tree_configuration_driven_parameters(
    regression_config,
):
    """Verify that constructor parameters are not hardcoded."""

    config = regression_config

    settings = config["task_settings"]["regression"]["models"][
        "decision_tree"
    ]

    settings["max_depth"] = 5
    settings["min_samples_leaf"] = 3
    settings["random_state"] = 17

    original = deepcopy(config)

    estimator = get_model("decision_tree", config)

    assert estimator.max_depth == 5
    assert estimator.min_samples_leaf == 3
    assert estimator.random_state == 17
    assert config == original


def test_decision_tree_training_pipeline(
    regression_config,
    synthetic_data,
):
    """Verify training-only imputation and unscaled preprocessing."""

    config = regression_config
    original = deepcopy(config)

    partitions, _, calls = synthetic_data
    X, y = partitions["train"]

    pipeline = train.train_model("decision_tree", config)

    assert list(pipeline.named_steps) == [
        "preprocess",
        "model",
    ]

    estimator = pipeline.named_steps["model"]

    assert isinstance(estimator, DecisionTreeRegressor)
    assert hasattr(estimator, "tree_")

    assert np.isfinite(pipeline.fit_seconds_)
    assert pipeline.fit_seconds_ >= 0

    predictions = pipeline.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()

    preprocessor = pipeline.named_steps["preprocess"]

    numeric = preprocessor.named_transformers_["numeric"]
    categorical = preprocessor.named_transformers_["categorical"]

    assert "imputer" in numeric.named_steps
    assert "scaler" not in numeric.named_steps

    columns = config["task_settings"]["regression"][
        "numeric_features"
    ]

    expected_medians = np.nanmedian(
        X[columns].to_numpy(),
        axis=0,
    )

    np.testing.assert_allclose(
        numeric.named_steps["imputer"].statistics_,
        expected_medians,
    )

    encoder = categorical.named_steps["encoder"]

    assert encoder.handle_unknown == "ignore"
    assert encoder.sparse_output is True

    assert calls == ["train"]
    assert config == original


def test_decision_tree_training_parameter_overrides(
    regression_config,
    synthetic_data,
):
    """Verify optional estimator overrides without config mutation."""

    config = regression_config
    original = deepcopy(config)

    params = {
        "max_depth": 3,
        "min_samples_leaf": 4,
        "min_samples_split": 10,
    }

    original_params = deepcopy(params)

    pipeline = train.train_model(
        "decision_tree",
        config,
        params=params,
    )

    estimator = pipeline.named_steps["model"]

    assert estimator.max_depth == 3
    assert estimator.min_samples_leaf == 4
    assert estimator.min_samples_split == 10
    assert estimator.get_depth() <= 3

    assert synthetic_data[2] == ["train"]
    assert config == original
    assert params == original_params


def test_decision_tree_repeatability(
    regression_config,
    synthetic_data,
):
    """Verify repeatable predictions with the configured random seed."""

    config = regression_config

    first = train.train_model("decision_tree", config)
    second = train.train_model("decision_tree", config)

    X_validation, _ = synthetic_data[0]["validation"]

    np.testing.assert_array_equal(
        first.predict(X_validation),
        second.predict(X_validation),
    )

    assert (
        first.named_steps["model"]
        is not second.named_steps["model"]
    )

    assert synthetic_data[2] == ["train", "train"]


def test_decision_tree_cv_matches_independent_folds(
    regression_config,
    synthetic_data,
):
    """Compare official CV metrics against manual canonical folds."""

    config = regression_config
    original = deepcopy(config)

    partitions, saved, calls = synthetic_data

    X, y = partitions["train"]

    pipeline = fresh_decision_tree_pipeline(config)

    record = evaluate.evaluate_cv(
        pipeline,
        "decision_tree",
        config,
        configuration="baseline",
        representation="original",
    )

    expected = []

    cv = PredefinedSplit(saved["train"]["cv_fold"])

    for fit_indices, held_out_indices in cv.split():

        fitted = clone(pipeline).fit(
            X.iloc[fit_indices],
            y.iloc[fit_indices],
        )

        predictions = fitted.predict(
            X.iloc[held_out_indices]
        )

        expected.append(
            independent_metrics(
                y.iloc[held_out_indices],
                predictions,
            )
        )

    assert len(expected) == 5

    for key in ("mae", "mse", "rmse", "r2"):

        mean_metric = np.mean(
            [metrics[key] for metrics in expected]
        )

        assert record["metrics"][key] == pytest.approx(
            mean_metric,
            rel=1e-9,
            abs=1e-8,
        )

    assert record["experiment_id"] == (
        "regression:decision_tree:baseline:"
        "original:cv:supervised"
    )

    assert record["model"] == "decision_tree"
    assert record["configuration"] == "baseline"
    assert record["representation"] == "original"
    assert record["evaluation_split"] == "cv"
    assert record["preprocessing"] == (
        "schema_v1:unscaled:sparse"
    )

    assert record["split_hash"] == (
        saved["manifest"]["split_hash"]
    )

    assert record["parameters"] == get_model(
        "decision_tree", config
    ).get_params(deep=False)

    assert np.isfinite(record["training_time"])
    assert record["training_time"] >= 0

    # Cross-validation must not fit the original pipeline.
    assert not hasattr(
        pipeline.named_steps["model"],
        "tree_",
    )

    assert calls == ["train"]
    assert config == original


def test_decision_tree_validation_without_refitting(
    regression_config,
    synthetic_data,
    monkeypatch,
):
    """Verify independent validation using an already fitted tree."""

    config = regression_config
    original = deepcopy(config)

    pipeline = train.train_model(
        "decision_tree",
        config,
    )

    X, y = synthetic_data[0]["validation"]

    predictions = pipeline.predict(X)

    expected = independent_metrics(y, predictions)

    estimator = pipeline.named_steps["model"]

    original_tree = estimator.tree_

    original_values = estimator.tree_.value.copy()

    def forbidden_fit(*args, **kwargs):
        pytest.fail(
            "Validation must not refit the Decision Tree."
        )

    monkeypatch.setattr(
        pipeline,
        "fit",
        forbidden_fit,
    )

    monkeypatch.setattr(
        estimator,
        "fit",
        forbidden_fit,
    )

    record = evaluate.evaluate_model(
        pipeline,
        "decision_tree",
        config,
        configuration="baseline",
        split="validation",
        representation="original",
    )

    assert record["metrics"] == pytest.approx(expected)

    assert record["experiment_id"] == (
        "regression:decision_tree:baseline:"
        "original:validation:supervised"
    )

    assert record["preprocessing"] == (
        "schema_v1:unscaled:sparse"
    )

    assert record["training_time"] == pipeline.fit_seconds_

    assert record["split_hash"] == (
        synthetic_data[1]["manifest"]["split_hash"]
    )

    assert estimator.tree_ is original_tree

    np.testing.assert_array_equal(
        estimator.tree_.value,
        original_values,
    )

    assert synthetic_data[2] == ["train", "validation"]
    assert config == original


def test_decision_tree_baseline_parameter_mismatch(
    regression_config,
    synthetic_data,
):
    """Reject modified parameters reported as an untuned baseline."""

    config = regression_config

    pipeline = fresh_decision_tree_pipeline(config)

    pipeline.set_params(model__max_depth=5)

    with pytest.raises(
        ValueError,
        match="Baseline parameters",
    ):
        evaluate.evaluate_cv(
            pipeline,
            "decision_tree",
            config,
            configuration="baseline",
        )

    assert synthetic_data[2] == []


def test_decision_tree_estimator_mismatch(
    regression_config,
    synthetic_data,
):
    """Reject a Ridge pipeline incorrectly labelled as Decision Tree."""

    config = regression_config

    pipeline = fresh_pipeline(config)

    with pytest.raises(
        ValueError,
        match="Estimator does not match",
    ):
        evaluate.evaluate_cv(
            pipeline,
            "decision_tree",
            config,
        )

    assert synthetic_data[2] == []


@pytest.mark.parametrize(
    "split",
    ["validation", "test", "unknown"],
)
def test_decision_tree_invalid_training_split(
    regression_config,
    synthetic_data,
    split,
):
    """Restrict model fitting to authorized training partitions."""

    with pytest.raises(
        ValueError,
        match="Invalid regression training split",
    ):
        train.train_model(
            "decision_tree",
            regression_config,
            split=split,
        )

    assert synthetic_data[2] == []


def test_decision_tree_combined_training_locked(
    regression_config,
    synthetic_data,
):
    """Prevent premature training and validation combination."""

    with pytest.raises(PermissionError):
        train.train_model(
            "decision_tree",
            regression_config,
            split="train_validation",
        )

    assert synthetic_data[2] == []


def test_decision_tree_final_test_locked(
    regression_config,
    synthetic_data,
):
    """Prevent unauthorized final-test evaluation."""

    pipeline = fresh_decision_tree_pipeline(
        regression_config
    )

    with pytest.raises(PermissionError):
        evaluate.evaluate_model(
            pipeline,
            "decision_tree",
            regression_config,
            configuration="baseline",
            split="test",
        )

    assert synthetic_data[2] == []



# ============================================================
# Milestone 2: Random Forest Regression
# ============================================================


@pytest.fixture
def random_forest_config(regression_config):
    """Use a smaller forest for fast synthetic integration tests."""

    config = deepcopy(regression_config)

    config["task_settings"]["regression"]["models"][
        "random_forest"
    ]["n_estimators"] = 5

    return config


def fresh_random_forest_pipeline(config):
    """Construct an unfitted original-feature Random Forest pipeline."""

    return build_model_pipeline(
        task="regression",
        estimator=get_model("random_forest", config),
        config=config,
        scale_numeric=False,
        dense_output=False,
    )


def test_random_forest_constructor(regression_config):
    """Verify the actual baseline configuration and fresh instances."""

    config = regression_config
    original = deepcopy(config)

    first = get_model("random_forest", config)
    second = get_model("random_forest", config)

    assert isinstance(first, RandomForestRegressor)
    assert first is not second

    configured = config["task_settings"]["regression"]["models"][
        "random_forest"
    ]

    for name, value in configured.items():
        assert first.get_params(deep=False)[name] == value

    assert first.n_estimators == 100
    assert first.random_state == 42
    assert first.n_jobs == 1
    assert first.bootstrap is True
    assert first.max_depth is None
    assert not hasattr(first, "estimators_")
    assert config == original


def test_random_forest_missing_configuration(regression_config):
    """Reject construction when model configuration is missing."""

    del regression_config["task_settings"]["regression"]["models"][
        "random_forest"
    ]

    with pytest.raises(
        ValueError,
        match="Missing regression configuration",
    ):
        get_model("random_forest", regression_config)


def test_random_forest_configuration_driven_parameters(
    regression_config,
):
    """Verify that constructor parameters are not hardcoded."""

    config = regression_config

    settings = config["task_settings"]["regression"]["models"][
        "random_forest"
    ]

    settings["n_estimators"] = 10
    settings["max_depth"] = 5
    settings["min_samples_leaf"] = 3
    settings["random_state"] = 17

    original = deepcopy(config)

    estimator = get_model("random_forest", config)

    assert estimator.n_estimators == 10
    assert estimator.max_depth == 5
    assert estimator.min_samples_leaf == 3
    assert estimator.random_state == 17
    assert config == original


def test_random_forest_training_pipeline(
    random_forest_config,
    synthetic_data,
):
    """Verify training-only preprocessing and ensemble fitting."""

    config = random_forest_config
    original = deepcopy(config)

    partitions, _, calls = synthetic_data
    X, y = partitions["train"]

    pipeline = train.train_model("random_forest", config)

    assert list(pipeline.named_steps) == [
        "preprocess",
        "model",
    ]

    estimator = pipeline.named_steps["model"]

    assert isinstance(estimator, RandomForestRegressor)
    assert hasattr(estimator, "estimators_")
    assert len(estimator.estimators_) == 5

    assert all(
        isinstance(tree, DecisionTreeRegressor)
        for tree in estimator.estimators_
    )

    assert np.isfinite(pipeline.fit_seconds_)
    assert pipeline.fit_seconds_ >= 0

    predictions = pipeline.predict(X)

    assert predictions.shape == y.shape
    assert np.isfinite(predictions).all()

    preprocessor = pipeline.named_steps["preprocess"]

    numeric = preprocessor.named_transformers_["numeric"]
    categorical = preprocessor.named_transformers_["categorical"]

    assert "imputer" in numeric.named_steps
    assert "scaler" not in numeric.named_steps

    columns = config["task_settings"]["regression"][
        "numeric_features"
    ]

    expected_medians = np.nanmedian(
        X[columns].to_numpy(),
        axis=0,
    )

    np.testing.assert_allclose(
        numeric.named_steps["imputer"].statistics_,
        expected_medians,
    )

    encoder = categorical.named_steps["encoder"]

    assert encoder.handle_unknown == "ignore"
    assert encoder.sparse_output is True

    # Verify that the ensemble prediction is the mean
    # of its individual Decision Tree predictions.
    transformed = preprocessor.transform(X)

    tree_predictions = np.vstack([
        tree.predict(transformed)
        for tree in estimator.estimators_
    ])

    np.testing.assert_allclose(
        predictions,
        tree_predictions.mean(axis=0),
        rtol=1e-9,
        atol=1e-8,
    )

    assert calls == ["train"]
    assert config == original


def test_random_forest_training_parameter_overrides(
    random_forest_config,
    synthetic_data,
):
    """Verify optional estimator overrides without config mutation."""

    config = random_forest_config
    original = deepcopy(config)

    params = {
        "n_estimators": 7,
        "max_depth": 3,
        "min_samples_leaf": 4,
        "max_features": 0.5,
    }

    original_params = deepcopy(params)

    pipeline = train.train_model(
        "random_forest",
        config,
        params=params,
    )

    estimator = pipeline.named_steps["model"]

    assert estimator.n_estimators == 7
    assert estimator.max_depth == 3
    assert estimator.min_samples_leaf == 4
    assert estimator.max_features == 0.5

    assert len(estimator.estimators_) == 7

    assert all(
        tree.get_depth() <= 3
        for tree in estimator.estimators_
    )

    assert synthetic_data[2] == ["train"]
    assert config == original
    assert params == original_params


def test_random_forest_repeatability(
    random_forest_config,
    synthetic_data,
):
    """Verify repeatable predictions with the configured seed."""

    config = random_forest_config

    first = train.train_model("random_forest", config)
    second = train.train_model("random_forest", config)

    X_validation, _ = synthetic_data[0]["validation"]

    np.testing.assert_array_equal(
        first.predict(X_validation),
        second.predict(X_validation),
    )

    assert (
        first.named_steps["model"]
        is not second.named_steps["model"]
    )

    assert synthetic_data[2] == ["train", "train"]


def test_random_forest_cv_matches_independent_folds(
    random_forest_config,
    synthetic_data,
):
    """Compare CV metrics against manual canonical folds."""

    config = random_forest_config
    original = deepcopy(config)

    partitions, saved, calls = synthetic_data
    X, y = partitions["train"]

    pipeline = fresh_random_forest_pipeline(config)

    record = evaluate.evaluate_cv(
        pipeline,
        "random_forest",
        config,
        configuration="baseline",
        representation="original",
    )

    expected = []

    cv = PredefinedSplit(saved["train"]["cv_fold"])

    for fit_indices, held_out_indices in cv.split():

        fitted = clone(pipeline).fit(
            X.iloc[fit_indices],
            y.iloc[fit_indices],
        )

        predictions = fitted.predict(
            X.iloc[held_out_indices]
        )

        expected.append(
            independent_metrics(
                y.iloc[held_out_indices],
                predictions,
            )
        )

    assert len(expected) == 5

    for key in ("mae", "mse", "rmse", "r2"):

        mean_metric = np.mean([
            metrics[key]
            for metrics in expected
        ])

        assert record["metrics"][key] == pytest.approx(
            mean_metric,
            rel=1e-9,
            abs=1e-8,
        )

    assert record["experiment_id"] == (
        "regression:random_forest:baseline:"
        "original:cv:supervised"
    )

    assert record["model"] == "random_forest"
    assert record["configuration"] == "baseline"
    assert record["representation"] == "original"
    assert record["evaluation_split"] == "cv"

    assert record["preprocessing"] == (
        "schema_v1:unscaled:sparse"
    )

    assert record["split_hash"] == (
        saved["manifest"]["split_hash"]
    )

    assert record["parameters"] == get_model(
        "random_forest", config
    ).get_params(deep=False)

    assert np.isfinite(record["training_time"])
    assert record["training_time"] >= 0

    # CV fits cloned pipelines, not the original estimator.
    assert not hasattr(
        pipeline.named_steps["model"],
        "estimators_",
    )

    assert calls == ["train"]
    assert config == original


def test_random_forest_validation_without_refitting(
    random_forest_config,
    synthetic_data,
    monkeypatch,
):
    """Verify validation without refitting the forest."""

    config = random_forest_config
    original = deepcopy(config)

    pipeline = train.train_model(
        "random_forest",
        config,
    )

    X, y = synthetic_data[0]["validation"]

    predictions = pipeline.predict(X)
    expected = independent_metrics(y, predictions)

    estimator = pipeline.named_steps["model"]

    original_trees = tuple(estimator.estimators_)

    original_values = [
        tree.tree_.value.copy()
        for tree in original_trees
    ]

    def forbidden_fit(*args, **kwargs):
        pytest.fail(
            "Validation must not refit the Random Forest."
        )

    monkeypatch.setattr(
        pipeline,
        "fit",
        forbidden_fit,
    )

    monkeypatch.setattr(
        estimator,
        "fit",
        forbidden_fit,
    )

    record = evaluate.evaluate_model(
        pipeline,
        "random_forest",
        config,
        configuration="baseline",
        split="validation",
        representation="original",
    )

    assert record["metrics"] == pytest.approx(expected)

    assert record["experiment_id"] == (
        "regression:random_forest:baseline:"
        "original:validation:supervised"
    )

    assert record["preprocessing"] == (
        "schema_v1:unscaled:sparse"
    )

    assert record["training_time"] == pipeline.fit_seconds_

    assert record["split_hash"] == (
        synthetic_data[1]["manifest"]["split_hash"]
    )

    assert len(estimator.estimators_) == len(original_trees)

    for current, previous, values in zip(
        estimator.estimators_,
        original_trees,
        original_values,
    ):

        assert current is previous

        np.testing.assert_array_equal(
            current.tree_.value,
            values,
        )

    np.testing.assert_array_equal(
        pipeline.predict(X),
        predictions,
    )

    assert synthetic_data[2] == ["train", "validation"]
    assert config == original


def test_random_forest_baseline_parameter_mismatch(
    random_forest_config,
    synthetic_data,
):
    """Reject changed parameters labelled as a baseline."""

    config = random_forest_config

    pipeline = fresh_random_forest_pipeline(config)

    pipeline.set_params(model__max_depth=5)

    with pytest.raises(
        ValueError,
        match="Baseline parameters",
    ):
        evaluate.evaluate_cv(
            pipeline,
            "random_forest",
            config,
            configuration="baseline",
        )

    assert synthetic_data[2] == []


def test_random_forest_estimator_mismatch(
    random_forest_config,
    synthetic_data,
):
    """Reject an incorrectly labelled Decision Tree pipeline."""

    config = random_forest_config

    pipeline = fresh_decision_tree_pipeline(config)

    with pytest.raises(
        ValueError,
        match="Estimator does not match",
    ):
        evaluate.evaluate_cv(
            pipeline,
            "random_forest",
            config,
        )

    assert synthetic_data[2] == []


@pytest.mark.parametrize(
    "split",
    ["validation", "test", "unknown"],
)
def test_random_forest_invalid_training_split(
    random_forest_config,
    synthetic_data,
    split,
):
    """Restrict fitting to authorized training partitions."""

    with pytest.raises(
        ValueError,
        match="Invalid regression training split",
    ):
        train.train_model(
            "random_forest",
            random_forest_config,
            split=split,
        )

    assert synthetic_data[2] == []


def test_random_forest_combined_training_locked(
    random_forest_config,
    synthetic_data,
):
    """Prevent premature combined training and validation fitting."""

    with pytest.raises(PermissionError):
        train.train_model(
            "random_forest",
            random_forest_config,
            split="train_validation",
        )

    assert synthetic_data[2] == []


def test_random_forest_final_test_locked(
    random_forest_config,
    synthetic_data,
):
    """Prevent unauthorized final-test evaluation."""

    pipeline = fresh_random_forest_pipeline(
        random_forest_config
    )

    with pytest.raises(PermissionError):
        evaluate.evaluate_model(
            pipeline,
            "random_forest",
            random_forest_config,
            configuration="baseline",
            split="test",
        )

    assert synthetic_data[2] == []
