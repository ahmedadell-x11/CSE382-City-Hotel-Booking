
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
