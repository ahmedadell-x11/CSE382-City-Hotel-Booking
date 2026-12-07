
"""Tests for the shared hyperparameter search utility."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError
from sklearn.linear_model import (
    Ridge,
    LogisticRegression,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.tuning.search import run_search


@pytest.fixture
def search_config():
    """Independent configuration for tuning tests."""

    return {
        "project": {
            "random_state": 42,
        },
        "evaluation": {
            "cv_folds": 5,
            "n_jobs": 1,
            "search_iterations": 12,
            "final_test_locked": True,
        },
    }


@pytest.fixture
def training_data():
    """Synthetic data with five balanced CV folds."""

    X = pd.DataFrame({
        "feature_1": np.arange(20, dtype=float),
        "feature_2": np.tile([0.0, 1.0], 10),
    })

    y = pd.Series(
        2 * X["feature_1"] + 5,
        index=X.index,
    )

    cv = PredefinedSplit(
        test_fold=np.repeat(
            np.arange(5),
            4,
        )
    )

    return X, y, cv


@pytest.fixture
def ridge_pipeline():
    """Simple unfitted regression pipeline."""

    return Pipeline([
        ("preprocess", StandardScaler()),
        ("model", Ridge()),
    ])


def test_grid_search(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    result = run_search(
        ridge_pipeline,
        {"model__alpha": [0.1, 1.0, 10.0]},
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="grid",
    )

    assert set(result) == {
        "best_params",
        "best_cv_score",
        "search_space",
        "optimization_metric",
        "cv_results",
        "fit_seconds",
    }

    assert len(result["cv_results"]) == 3

    assert result["optimization_metric"] == "mae"

    assert result["best_cv_score"] >= 0

    assert result["best_cv_score"] == min(
        candidate["mean_score"]
        for candidate in result["cv_results"]
    )

    assert "alpha" in result["best_params"]

    assert "model__alpha" not in result["best_params"]

    assert result["fit_seconds"] >= 0

    for candidate in result["cv_results"]:

        assert len(candidate["fold_scores"]) == 5

        assert candidate["status"] == "ok"

        assert candidate["reason"] is None

        assert candidate["mean_score"] >= 0

        assert candidate["std_score"] >= 0


def test_random_search_limit(
    training_data,
    search_config,
):
    X, y, cv = training_data

    pipeline = Pipeline([
        ("preprocess", StandardScaler()),
        (
            "model",
            DecisionTreeRegressor(random_state=42),
        ),
    ])

    result = run_search(
        pipeline,
        {
            "model__max_depth": [2, 3, 4, 5, 6],
            "model__min_samples_leaf": [1, 2, 3, 4],
        },
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="random",
    )

    # 20 possible combinations, but only 12 sampled.
    assert len(result["cv_results"]) == 12


def test_random_search_small_space(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    result = run_search(
        ridge_pipeline,
        {"model__alpha": [0.1, 1.0]},
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="random",
    )

    assert len(result["cv_results"]) == 2


def test_random_search_reproducibility(
    training_data,
    search_config,
):
    X, y, cv = training_data

    pipeline = Pipeline([
        ("preprocess", StandardScaler()),
        (
            "model",
            DecisionTreeRegressor(random_state=42),
        ),
    ])

    space = {
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_samples_leaf": [1, 2, 3, 4],
    }

    first = run_search(
        pipeline,
        space,
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="random",
    )

    second = run_search(
        pipeline,
        space,
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="random",
    )

    assert first["best_params"] == second["best_params"]

    assert first["best_cv_score"] == pytest.approx(
        second["best_cv_score"]
    )

    assert [
        c["params"]
        for c in first["cv_results"]
    ] == [
        c["params"]
        for c in second["cv_results"]
    ]


def test_classification_search(
    training_data,
    search_config,
):
    X, _, cv = training_data

    y = pd.Series(
        np.tile([0, 1], 10),
        index=X.index,
    )

    pipeline = Pipeline([
        ("preprocess", StandardScaler()),
        (
            "model",
            LogisticRegression(
                random_state=42,
                max_iter=1000,
            ),
        ),
    ])

    result = run_search(
        pipeline,
        {"model__C": [0.1, 1.0, 10.0]},
        X,
        y,
        cv,
        "f1",
        search_config,
        method="grid",
    )

    assert result["optimization_metric"] == "f1"

    assert 0 <= result["best_cv_score"] <= 1

    assert result["best_cv_score"] == max(
        candidate["mean_score"]
        for candidate in result["cv_results"]
    )


def test_original_pipeline_remains_unfitted(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    run_search(
        ridge_pipeline,
        {"model__alpha": [0.1, 1.0]},
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="grid",
    )

    with pytest.raises(NotFittedError):
        check_is_fitted(
            ridge_pipeline.named_steps["model"]
        )


@pytest.mark.parametrize(
    "space",
    [
        {},
        {"alpha": [1.0]},
        {"model__unknown": [1]},
        {"model__alpha": []},
    ],
)
def test_invalid_search_space(
    ridge_pipeline,
    training_data,
    search_config,
    space,
):
    X, y, cv = training_data

    with pytest.raises(ValueError):
        run_search(
            ridge_pipeline,
            space,
            X,
            y,
            cv,
            "neg_mean_absolute_error",
            search_config,
            method="grid",
        )


def test_invalid_method(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    with pytest.raises(
        ValueError,
        match="Search method",
    ):
        run_search(
            ridge_pipeline,
            {"model__alpha": [1.0]},
            X,
            y,
            cv,
            "neg_mean_absolute_error",
            search_config,
            method="invalid",
        )


def test_invalid_scoring(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    with pytest.raises(
        ValueError,
        match="Unsupported scoring",
    ):
        run_search(
            ridge_pipeline,
            {"model__alpha": [1.0]},
            X,
            y,
            cv,
            "accuracy",
            search_config,
            method="grid",
        )


def test_misaligned_training_data(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    y = y.iloc[::-1]

    with pytest.raises(
        ValueError,
        match="not aligned",
    ):
        run_search(
            ridge_pipeline,
            {"model__alpha": [1.0]},
            X,
            y,
            cv,
            "neg_mean_absolute_error",
            search_config,
            method="grid",
        )


def test_invalid_cv_folds(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, _ = training_data

    invalid_cv = PredefinedSplit(
        test_fold=np.repeat(
            np.arange(4),
            5,
        )
    )

    with pytest.raises(
        ValueError,
        match="Invalid CV fold",
    ):
        run_search(
            ridge_pipeline,
            {"model__alpha": [1.0]},
            X,
            y,
            invalid_cv,
            "neg_mean_absolute_error",
            search_config,
            method="grid",
        )


def test_final_test_must_remain_locked(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    config = deepcopy(search_config)

    config["evaluation"]["final_test_locked"] = False

    with pytest.raises(
        ValueError,
        match="must remain locked",
    ):
        run_search(
            ridge_pipeline,
            {"model__alpha": [1.0]},
            X,
            y,
            cv,
            "neg_mean_absolute_error",
            config,
            method="grid",
        )


def test_failed_candidate_is_recorded(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    # Negative alpha is invalid for Ridge.
    with pytest.warns(Warning):

        result = run_search(
            ridge_pipeline,
            {"model__alpha": [-1.0, 1.0]},
            X,
            y,
            cv,
            "neg_mean_absolute_error",
            search_config,
            method="grid",
        )

    failed = [
        candidate
        for candidate in result["cv_results"]
        if candidate["status"] == "failed"
    ]

    assert len(failed) == 1

    assert failed[0]["mean_score"] is None

    assert failed[0]["reason"] is not None

    assert result["best_params"] == {
        "alpha": 1.0,
    }


def test_search_results_json_serializable(
    ridge_pipeline,
    training_data,
    search_config,
):
    X, y, cv = training_data

    result = run_search(
        ridge_pipeline,
        {"model__alpha": [0.1, 1.0]},
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        search_config,
        method="grid",
    )

    serialized = json.dumps(
        result,
        allow_nan=False,
    )

    assert json.loads(serialized) == result


# Shared experiment logger tests.

import csv

from src.tuning.experiment_logger import (
    RESULT_COLUMNS,
    write_results,
    write_search_results,
)


@pytest.fixture
def logger_config(tmp_path):
    """Use a temporary output directory for isolated tests."""

    return {
        "paths": {
            "outputs": str(tmp_path),
        },
        "evaluation": {
            "cv_folds": 5,
        },
    }


@pytest.fixture
def result_record():

    return {
        "experiment_id": (
            "regression:ridge:baseline:"
            "original:validation:supervised"
        ),
        "task": "regression",
        "model": "ridge",
        "configuration": "baseline",
        "representation": "original",
        "preprocessing": "schema_v1:scaled:sparse",
        "parameters": {
            "alpha": 1.0,
        },
        "evaluation_split": "validation",
        "metrics": {
            "mae": 10.0,
            "mse": 150.0,
            "rmse": 150.0 ** 0.5,
            "r2": 0.85,
        },
        "training_time": 0.5,
        "split_hash": "a" * 64,
        "seed": 42,
        "sample_id": "supervised",
    }


@pytest.fixture
def search_record():

    return {
        "task": "regression",
        "model": "ridge",
        "representation": "original",
        "method": "grid",
        "search_space": {
            "alpha": [1.0],
        },
        "optimization_metric": "mae",
        "best_params": {
            "alpha": 1.0,
        },
        "best_cv_score": 10.0,
        "fit_seconds": 0.8,
        "split_hash": "a" * 64,
        "candidates": [
            {
                "params": {
                    "alpha": 1.0,
                },
                "mean_score": 10.0,
                "std_score": 0.0,
                "fold_scores": [
                    10.0,
                    10.0,
                    10.0,
                    10.0,
                    10.0,
                ],
                "fit_seconds": 0.1,
                "status": "ok",
                "reason": None,
            }
        ],
    }


def test_write_results_csv(
    logger_config,
    result_record,
    tmp_path,
):
    write_results(
        "regression",
        [result_record],
        logger_config,
    )

    path = tmp_path / "regression" / "results.csv"

    assert path.is_file()

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        assert reader.fieldnames == RESULT_COLUMNS

        rows = list(reader)

    assert len(rows) == 1

    assert json.loads(rows[0]["parameters"]) == (
        result_record["parameters"]
    )

    assert json.loads(rows[0]["metrics"]) == (
        result_record["metrics"]
    )


def test_results_deterministic_overwrite(
    logger_config,
    result_record,
    tmp_path,
):
    second = deepcopy(result_record)

    second["configuration"] = "tuned"

    second["experiment_id"] = (
        "regression:ridge:tuned:"
        "original:validation:supervised"
    )

    write_results(
        "regression",
        [result_record, second],
        logger_config,
    )

    path = tmp_path / "regression" / "results.csv"

    original = path.read_bytes()

    write_results(
        "regression",
        [second, result_record],
        logger_config,
    )

    assert path.read_bytes() == original


def test_duplicate_experiment_rejected(
    logger_config,
    result_record,
):
    with pytest.raises(
        ValueError,
        match="Duplicate experiment_id",
    ):
        write_results(
            "regression",
            [result_record, result_record],
            logger_config,
        )


def test_invalid_result_fields(
    logger_config,
    result_record,
):
    del result_record["metrics"]

    with pytest.raises(ValueError):
        write_results(
            "regression",
            [result_record],
            logger_config,
        )


def test_nonfinite_metric_rejected(
    logger_config,
    result_record,
):
    result_record["metrics"]["mae"] = np.nan

    with pytest.raises(
        ValueError,
        match="NaN and Infinity",
    ):
        write_results(
            "regression",
            [result_record],
            logger_config,
        )


def test_numpy_values_serialized(
    logger_config,
    result_record,
    tmp_path,
):
    result_record["metrics"]["mae"] = np.float64(10.0)

    result_record["seed"] = np.int64(42)

    write_results(
        "regression",
        [result_record],
        logger_config,
    )

    path = tmp_path / "regression" / "results.csv"

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        row = next(csv.DictReader(file))

    assert json.loads(row["metrics"])["mae"] == 10.0

    assert row["seed"] == "42"


def test_write_search_json(
    logger_config,
    search_record,
    tmp_path,
):
    write_search_results(
        "regression",
        [search_record],
        logger_config,
    )

    path = tmp_path / "regression" / "search_results.json"

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored == [search_record]


def test_search_deterministic_overwrite(
    logger_config,
    search_record,
    tmp_path,
):
    write_search_results(
        "regression",
        [search_record],
        logger_config,
    )

    path = tmp_path / "regression" / "search_results.json"

    original = path.read_bytes()

    write_search_results(
        "regression",
        [search_record],
        logger_config,
    )

    assert path.read_bytes() == original


def test_duplicate_search_rejected(
    logger_config,
    search_record,
):
    with pytest.raises(
        ValueError,
        match="Duplicate search record",
    ):
        write_search_results(
            "regression",
            [search_record, search_record],
            logger_config,
        )


def test_failed_candidate_requires_reason(
    logger_config,
    search_record,
):
    candidate = search_record["candidates"][0]

    candidate["status"] = "failed"
    candidate["mean_score"] = None
    candidate["std_score"] = None
    candidate["reason"] = None

    with pytest.raises(
        ValueError,
        match="require a reason",
    ):
        write_search_results(
            "regression",
            [search_record],
            logger_config,
        )


def test_failed_candidate_preserved(
    logger_config,
    search_record,
    tmp_path,
):
    failed = deepcopy(
        search_record["candidates"][0]
    )

    failed["params"] = {"alpha": -1.0}
    failed["status"] = "failed"
    failed["mean_score"] = None
    failed["std_score"] = None
    failed["fold_scores"] = [None] * 5
    failed["reason"] = "Invalid alpha."

    search_record["candidates"].append(failed)

    search_record["search_space"]["alpha"].append(-1.0)

    write_search_results(
        "regression",
        [search_record],
        logger_config,
    )

    path = tmp_path / "regression" / "search_results.json"

    restored = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert restored[0]["candidates"][1] == failed


def test_prefixed_parameters_rejected(
    logger_config,
    result_record,
):
    result_record["parameters"] = {
        "model__alpha": 1.0,
    }

    with pytest.raises(
        ValueError,
        match="unprefixed",
    ):
        write_results(
            "regression",
            [result_record],
            logger_config,
        )


def test_classification_result(
    logger_config,
    result_record,
    tmp_path,
):
    record = deepcopy(result_record)

    record.update({
        "task": "classification",
        "model": "logistic_regression",
        "experiment_id": (
            "classification:logistic_regression:"
            "baseline:original:validation:supervised"
        ),
        "parameters": {"C": 1.0},
        "metrics": {
            "accuracy": 0.8,
            "precision": 0.75,
            "recall": 0.75,
            "f1": 0.75,
            "roc_auc": 0.85,
            "pr_auc": 0.8,
            "confusion_matrix": [
                [5, 1],
                [1, 3],
            ],
        },
    })

    write_results(
        "classification",
        [record],
        logger_config,
    )

    assert (
        tmp_path / "classification" / "results.csv"
    ).is_file()


def test_dimensionality_reduction_result(
    logger_config,
    result_record,
    tmp_path,
):
    record = deepcopy(result_record)

    record.update({
        "task": "dimensionality_reduction",
        "representation": "pca",
        "preprocessing": "schema_v1:scaled:dense",
        "experiment_id": (
            "dimensionality_reduction:ridge:"
            "baseline:pca:validation:supervised"
        ),
    })

    write_results(
        "dimensionality_reduction",
        [record],
        logger_config,
    )

    assert (
        tmp_path
        / "dimensionality_reduction"
        / "results.csv"
    ).is_file()


def test_clustering_search(
    logger_config,
    search_record,
    tmp_path,
):
    record = deepcopy(search_record)

    record.update({
        "task": "clustering",
        "model": "kmeans",
        "method": "systematic",
        "optimization_metric": "silhouette",
        "search_space": {
            "n_clusters": [2],
        },
        "best_params": {
            "n_clusters": 2,
        },
        "best_cv_score": 0.8,
        "candidates": [
            {
                "params": {"n_clusters": 2},
                "mean_score": 0.8,
                "std_score": None,
                "fold_scores": [],
                "fit_seconds": 0.2,
                "status": "ok",
                "reason": None,
                "sample_id": "common_sample",
                "metrics": {
                    "silhouette": 0.8,
                    "davies_bouldin": 0.2,
                    "n_clusters": 2,
                    "cluster_sizes": {
                        "0": 2500,
                        "1": 2500,
                    },
                },
            }
        ],
    })

    write_search_results(
        "clustering",
        [record],
        logger_config,
    )

    path = (
        tmp_path
        / "clustering"
        / "search_results.json"
    )

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == [record]
