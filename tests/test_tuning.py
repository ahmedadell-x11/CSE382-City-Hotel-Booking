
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
def training_data(monkeypatch):
    """Synthetic data with five balanced canonical CV folds."""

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

    canonical_train = pd.DataFrame({
        "row_id": X.index.to_numpy(copy=True),
        "cv_fold": cv.test_fold.copy(),
    })

    def mock_load_splits(config):
        return {
            "train": canonical_train.copy(deep=True),
        }

    monkeypatch.setattr(
        "src.tuning.search.load_splits",
        mock_load_splits,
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
    """Use a temporary output directory and canonical manifest."""

    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "split_manifest.json").write_text(
        json.dumps({"split_hash": "a" * 64}), encoding="utf-8"
    )

    return {
        "split": {"directory": str(splits)},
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

    record["split_hash"] = "b" * 64
    write_search_results("clustering", [record], logger_config)
    del logger_config["split"]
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

    record["candidates"][0]["mean_score"] = 0.7
    record["best_cv_score"] = 0.7
    with pytest.raises(ValueError, match="silhouette"):
        write_search_results("clustering", [record], logger_config)
    record["candidates"][0]["mean_score"] = 0.8
    record["best_cv_score"] = 0.8
    record["split_hash"] = "invalid"
    with pytest.raises(ValueError, match="checksum"):
        write_search_results("clustering", [record], logger_config)


# Canonical cross-validation verification tests.


@pytest.mark.parametrize(
    "case, expected_error",
    [
        ("wrong_ids", "Training row IDs"),
        ("wrong_order", "Training row IDs"),
        ("missing_rows", "Training row IDs"),
        ("wrong_folds", "CV fold assignments"),
    ],
)
def test_canonical_cv_mismatch_rejected(
    ridge_pipeline,
    training_data,
    search_config,
    case,
    expected_error,
):
    X, y, cv = training_data

    if case == "wrong_ids":

        X = X.copy()
        y = y.copy()

        X.index = X.index + 100
        y.index = X.index

    elif case == "wrong_order":

        X = X.iloc[::-1]
        y = y.iloc[::-1]

        cv = PredefinedSplit(
            test_fold=cv.test_fold[::-1]
        )

    elif case == "missing_rows":

        X = X.iloc[:-1]
        y = y.iloc[:-1]

        cv = PredefinedSplit(
            test_fold=cv.test_fold[:-1]
        )

    elif case == "wrong_folds":

        modified_folds = cv.test_fold.copy()

        modified_folds[0] = 1

        cv = PredefinedSplit(
            test_fold=modified_folds
        )

    with pytest.raises(
        ValueError,
        match=expected_error,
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


def test_canonical_split_integrity_error_propagates(
    ridge_pipeline,
    training_data,
    search_config,
    monkeypatch,
):
    X, y, cv = training_data

    def corrupted_splits(config):
        raise ValueError("Split checksum mismatch.")

    monkeypatch.setattr(
        "src.tuning.search.load_splits",
        corrupted_splits,
    )

    with pytest.raises(
        ValueError,
        match="Split checksum mismatch",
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


def test_search_with_real_saved_split_files(tmp_path):
    """Verify canonical search using actual temporary split files."""

    import hashlib

    from src.utils.config import load_config_for_tasks
    from src.data.splits import create_splits

    config = load_config_for_tasks([])

    config["evaluation"]["n_jobs"] = 1

    dataset_path = tmp_path / "H2.csv"

    dataset_path.write_bytes(
        b"synthetic dataset for canonical CV integration"
    )

    config["data"]["path"] = str(dataset_path)

    config["split"]["directory"] = str(
        tmp_path / "splits"
    )

    df = pd.DataFrame({
        "row_id": np.arange(200, dtype=np.int64),
        "IsCanceled": np.tile([0, 1], 100),
    })

    df.attrs["dataset_sha256"] = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    df.attrs["cleaning_policy"] = (
        "deterministic_v1_drop_exact"
    )

    saved = create_splits(df, config)

    train = saved["train"]

    X = pd.DataFrame(
        {
            "feature_1": train["row_id"].to_numpy(
                dtype=float
            ),
        },
        index=train["row_id"].to_numpy(),
    )

    y = pd.Series(
        2 * X["feature_1"] + 5,
        index=X.index,
    )

    cv = PredefinedSplit(
        test_fold=train["cv_fold"].to_numpy()
    )

    pipeline = Pipeline([
        ("preprocess", StandardScaler()),
        ("model", Ridge()),
    ])

    result = run_search(
        pipeline,
        {"model__alpha": [0.1, 1.0]},
        X,
        y,
        cv,
        "neg_mean_absolute_error",
        config,
        method="grid",
    )

    assert len(X) == 140

    assert len(result["cv_results"]) == 2

    assert result["best_params"]["alpha"] in [
        0.1,
        1.0,
    ]

    assert all(
        candidate["status"] == "ok"
        for candidate in result["cv_results"]
    )

    assert config["evaluation"]["final_test_locked"] is True


@pytest.mark.parametrize("bad_hash", ["not-a-valid-hash", "b" * 64, "A" * 64, None])
@pytest.mark.parametrize("kind", ["result", "search"])
def test_logger_rejects_invalid_split_hash(logger_config, result_record, search_record, bad_hash, kind):
    record, writer = (result_record, write_results) if kind == "result" else (search_record, write_search_results)
    record["split_hash"] = bad_hash
    with pytest.raises(ValueError, match="split checksum|Split checksum"):
        writer("regression", [record], logger_config)


@pytest.mark.parametrize("case", ["wrong_params", "wrong_score", "nonoptimal", "failed_only", "null_score", "bool_score"])
def test_logger_rejects_invalid_winner(logger_config, search_record, case):
    candidate = search_record["candidates"][0]
    if case == "wrong_params":
        search_record["best_params"] = {"alpha": 2.0}
    elif case == "wrong_score":
        search_record["best_cv_score"] = 9.0
    elif case == "nonoptimal":
        other = deepcopy(candidate)
        other.update(params={"alpha": 2.0}, mean_score=9.0, fold_scores=[9.0] * 5)
        search_record["candidates"].append(other)
        search_record["search_space"]["alpha"].append(2.0)
    elif case == "failed_only":
        candidate.update(status="failed", reason="Invalid alpha", mean_score=None, std_score=None, fold_scores=[None] * 5)
    elif case == "null_score":
        candidate["mean_score"] = None
    else:
        search_record["best_cv_score"] = True
    with pytest.raises(ValueError, match="optimal successful|successful candidate|finite numbers"):
        write_search_results("regression", [search_record], logger_config)


@pytest.mark.parametrize("metric", ["mae", "f1", "silhouette"])
def test_logger_accepts_optimal_and_tied_winners(logger_config, search_record, metric):
    record = search_record
    candidate = record["candidates"][0]
    if metric == "f1":
        record.update(task="classification", model="logistic_regression", optimization_metric="f1")
    elif metric == "silhouette":
        record.update(task="clustering", model="kmeans", method="systematic", optimization_metric="silhouette")
        candidate.update(fold_scores=[], std_score=None, sample_id="common_sample", metrics={"silhouette": 0.8, "davies_bouldin": 0.2, "n_clusters": 2, "cluster_sizes": {"0": 2500, "1": 2500}})
    best = 0.2 if metric == "mae" else 0.8
    worse = 0.8 if metric == "mae" else 0.2
    candidate["mean_score"] = best
    candidate["fold_scores"] = [] if metric == "silhouette" else [best] * 5
    for alpha, value in [(2.0, worse), (3.0, best)]:
        other = deepcopy(candidate)
        other.update(params={"alpha": alpha}, mean_score=value, fold_scores=[] if metric == "silhouette" else [value] * 5)
        if metric == "silhouette":
            other["metrics"]["silhouette"] = value
        record["candidates"].append(other)
    record["search_space"]["alpha"] = [1.0, 2.0, 3.0]
    record.update(best_params={"alpha": 3.0}, best_cv_score=best)
    write_search_results(record["task"], [record], logger_config)
    record.update(best_params={"alpha": 2.0}, best_cv_score=worse)
    with pytest.raises(ValueError, match="optimal successful"):
        write_search_results(record["task"], [record], logger_config)


@pytest.mark.parametrize("scope,sample", [("cluster_sample", "common_sample"), ("cluster_full", "full_data")])
def test_clustering_result_accepts_independent_sample_hash(logger_config, result_record, tmp_path, scope, sample):
    result_record.update(task="clustering", model="kmeans", evaluation_split=scope,
                         sample_id=sample, split_hash="b" * 64,
                         parameters={"n_clusters": 2},
                         metrics={"silhouette": 0.8, "davies_bouldin": 0.2,
                                  "n_clusters": 2, "cluster_sizes": {"0": 5, "1": 5}},
                         experiment_id=f"clustering:kmeans:baseline:original:{scope}:{sample}")
    write_results("clustering", [result_record], logger_config)
    del logger_config["split"]
    write_results("clustering", [result_record], logger_config)
    assert "b" * 64 in (tmp_path / "clustering" / "results.csv").read_text()
    result_record["split_hash"] = "invalid"
    with pytest.raises(ValueError, match="checksum"):
        write_results("clustering", [result_record], logger_config)


@pytest.mark.parametrize("field,value", [("mean_score", 9.0), ("std_score", 1.0), ("fold_scores", [10.0, 10.0, None, 10.0, 10.0])])
def test_supervised_candidate_score_evidence(logger_config, search_record, field, value):
    search_record["candidates"][0][field] = value
    if field == "mean_score":
        search_record["best_cv_score"] = value
    with pytest.raises(ValueError, match="fold scores|finite numbers"):
        write_search_results("regression", [search_record], logger_config)


@pytest.mark.parametrize(
    "scope,sample",
    [
        ("cluster_sample", "common_sample"),
        ("cluster_full", "full_data")
    ]
)
def test_adjusted_clustering_preprocessing(
    logger_config, result_record, tmp_path, scope, sample
):
    result_record.update(
        task="clustering",
        model="kmeans",
        evaluation_split=scope,
        sample_id=sample,
        split_hash="b" * 64,
        parameters={"n_clusters": 2},
        metrics={
            "silhouette": 0.8,
            "davies_bouldin": 0.2,
            "n_clusters": 2,
            "cluster_sizes": {"0": 5, "1": 5}
        },
        experiment_id=(
            f"clustering:kmeans:baseline:original:{scope}:{sample}"
        )
    )

    path = tmp_path / "clustering" / "results.csv"

    for identifier in (
        "schema_v1:scaled:dense",
        "schema_v1:adjusted:dense"
    ):
        result_record["preprocessing"] = identifier
        write_results("clustering", [result_record], logger_config)

        with path.open(encoding="utf-8", newline="") as file:
            row = next(csv.DictReader(file))

        assert row["preprocessing"] == identifier

    original_bytes = path.read_bytes()

    for identifier in (
        "schema_v1:adjusted:sparse",
        "schema_v2:adjusted:dense"
    ):
        result_record["preprocessing"] = identifier

        with pytest.raises(
            ValueError, match="Invalid preprocessing identifier"
        ):
            write_results(
                "clustering", [result_record], logger_config
            )

        assert path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    "task",
    ["regression", "classification", "dimensionality_reduction"]
)
def test_adjusted_preprocessing_rejected_for_other_tasks(
    logger_config, result_record, tmp_path, task
):
    result_record["task"] = task

    if task == "classification":
        result_record.update(
            model="logistic_regression",
            parameters={"C": 1.0},
            metrics={
                "accuracy": 0.8,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.75,
                "roc_auc": 0.85,
                "pr_auc": 0.8,
                "confusion_matrix": [[5, 1], [1, 3]]
            }
        )

    if task == "dimensionality_reduction":
        result_record["representation"] = "pca"

    result_record["experiment_id"] = ":".join([
        task,
        result_record["model"],
        result_record["configuration"],
        result_record["representation"],
        result_record["evaluation_split"],
        result_record["sample_id"]
    ])

    # Confirm the existing identifier remains valid.
    write_results(task, [result_record], logger_config)

    path = tmp_path / task / "results.csv"
    original_bytes = path.read_bytes()

    result_record["preprocessing"] = "schema_v1:adjusted:dense"

    with pytest.raises(
        ValueError, match="Invalid preprocessing identifier"
    ):
        write_results(task, [result_record], logger_config)

    assert path.read_bytes() == original_bytes
