"""Automated tests for dimensionality reduction."""

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate

from src.utils.config import load_config_for_tasks
from src.features import pca as pca_module
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.features.lda import (
    build_lda,
    build_lda_pipeline,
)

from src.features.pca import (
    build_pca,
    build_pca_pipeline,
    estimate_dense_bytes,
    check_dense_memory,
    summarize_pca,
)


@pytest.fixture
def reduction_config():

    return load_config_for_tasks([
        "regression",
        "dimensionality_reduction",
    ])


@pytest.fixture
def synthetic_data(reduction_config):

    settings = reduction_config["task_settings"]["regression"]

    rng = np.random.default_rng(42)

    n_samples = 100

    values = {}

    for column in settings["numeric_features"]:

        values[column] = rng.integers(
            1,
            30,
            n_samples,
        ).astype(float)

    for column in settings["categorical_features"]:

        values[column] = np.where(
            np.arange(n_samples) % 2,
            "A",
            "B",
        )

    X = pd.DataFrame(values)

    y = (
        50
        + 2 * X["LeadTime"]
        + rng.normal(0, 3, n_samples)
    )

    return X, y


def test_pca_constructor(reduction_config):

    reducer = build_pca(reduction_config)

    assert isinstance(reducer, PCA)
    assert reducer.n_components == 0.95
    assert reducer.svd_solver == "full"

    assert not hasattr(
        reducer,
        "components_",
    )


def test_dense_memory_estimation():

    assert estimate_dense_bytes(100, 20) == 16000


def test_memory_limit(monkeypatch):

    monkeypatch.setattr(
        pca_module,
        "MAX_DENSE_BYTES",
        100,
    )

    with pytest.raises(MemoryError):

        check_dense_memory(
            100,
            20,
        )


def test_pca_pipeline(
    reduction_config,
    synthetic_data,
):

    X, y = synthetic_data

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(alpha=1.0),
        reduction_config,
    )

    assert list(pipeline.named_steps) == [
        "preprocess",
        "reducer",
        "model",
    ]

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)

    assert np.isfinite(predictions).all()

    summary = summarize_pca(pipeline)

    assert (
        summary["n_components"]
        <= summary["original_features"]
    )

    assert (
        summary["total_explained_variance"]
        >= 0.95
    )


def test_pca_pipeline_cloneable(
    reduction_config,
):

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(),
        reduction_config,
    )

    copied_pipeline = clone(pipeline)

    assert copied_pipeline is not pipeline

    assert not hasattr(
        copied_pipeline.named_steps["reducer"],
        "components_",
    )


def test_memory_guard_before_fit(
    reduction_config,
    synthetic_data,
    monkeypatch,
):

    X, y = synthetic_data

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(),
        reduction_config,
    )

    monkeypatch.setattr(
        pca_module,
        "MAX_DENSE_BYTES",
        1,
    )

    with pytest.raises(MemoryError):

        pipeline.fit(X, y)


def test_memory_guard_before_transform(
    reduction_config,
    synthetic_data,
    monkeypatch,
):

    X, y = synthetic_data

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(),
        reduction_config,
    )

    pipeline.fit(X, y)

    monkeypatch.setattr(
        pca_module,
        "MAX_DENSE_BYTES",
        1,
    )

    with pytest.raises(MemoryError):

        pipeline.predict(X)


def test_pca_fitted_inside_cv(
    reduction_config,
    synthetic_data,
):

    X, y = synthetic_data

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(),
        reduction_config,
    )

    cv = KFold(n_splits=5)

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error",
        return_estimator=True,
        error_score="raise",
    )

    for (fit_indices, _), fitted in zip(
        cv.split(X),
        results["estimator"],
    ):

        X_fit = X.iloc[fit_indices]

        encoded = fitted.named_steps[
            "preprocess"
        ].transform(X_fit)

        reducer = fitted.named_steps["reducer"]

        np.testing.assert_allclose(
            reducer.mean_,
            encoded.mean(axis=0),
            atol=1e-10,
        )

        assert (
            reducer.explained_variance_ratio_.sum()
            >= 0.95
        )

    # Cross-validation must not fit the original pipeline.
    assert not hasattr(
        pipeline.named_steps["reducer"],
        "components_",
    )

    # ==================================================
# LDA tests
# ==================================================


@pytest.fixture
def lda_config(reduction_config):
    """Create isolated classification settings for synthetic tests."""

    regression = reduction_config["task_settings"]["regression"]

    reduction_config["task_settings"]["classification"] = {
        "numeric_features": list(
            regression["numeric_features"]
        ),
        "categorical_features": list(
            regression["categorical_features"]
        ),
    }

    return reduction_config


@pytest.fixture
def binary_data(synthetic_data):
    """Create synthetic features and binary target labels."""

    X, y = synthetic_data

    labels = (y > y.median()).astype(int)

    return X, labels


def test_lda_constructor(lda_config):

    reducer = build_lda(lda_config)

    assert isinstance(
        reducer,
        LinearDiscriminantAnalysis,
    )

    assert reducer.n_components == 1
    assert reducer.solver == "svd"

    assert not hasattr(reducer, "classes_")


def test_invalid_lda_components(lda_config):

    lda_config["task_settings"][
        "dimensionality_reduction"
    ]["lda_components"] = 2

    with pytest.raises(ValueError):

        build_lda(lda_config)


def test_lda_rejects_regression(lda_config):

    with pytest.raises(ValueError):

        build_lda_pipeline(
            "regression",
            Ridge(),
            lda_config,
        )


def test_lda_pipeline(lda_config, binary_data):

    X, y = binary_data

    pipeline = build_lda_pipeline(
        "classification",
        LogisticRegression(max_iter=1000),
        lda_config,
    )

    pipeline.fit(X, y)

    encoded = pipeline.named_steps[
        "preprocess"
    ].transform(X)

    reduced = pipeline.named_steps[
        "reducer"
    ].transform(encoded)

    assert reduced.shape == (len(X), 1)

    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_lda_pipeline_cloneable(lda_config):

    pipeline = build_lda_pipeline(
        "classification",
        LogisticRegression(),
        lda_config,
    )

    copied_pipeline = clone(pipeline)

    assert copied_pipeline is not pipeline

    assert not hasattr(
        copied_pipeline.named_steps["reducer"],
        "classes_",
    )


def test_lda_memory_guard(
    lda_config,
    binary_data,
    monkeypatch,
):

    X, y = binary_data

    pipeline = build_lda_pipeline(
        "classification",
        LogisticRegression(),
        lda_config,
    )

    monkeypatch.setattr(
        pca_module,
        "MAX_DENSE_BYTES",
        1,
    )

    with pytest.raises(MemoryError):

        pipeline.fit(X, y)


def test_lda_fitted_inside_cv(
    lda_config,
    binary_data,
):

    X, y = binary_data

    pipeline = build_lda_pipeline(
        "classification",
        LogisticRegression(max_iter=1000),
        lda_config,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="f1",
        return_estimator=True,
        error_score="raise",
    )

    for (fit_indices, _), fitted in zip(
        cv.split(X, y),
        results["estimator"],
    ):

        X_fit = X.iloc[fit_indices]
        y_fit = y.iloc[fit_indices]

        encoded = fitted.named_steps[
            "preprocess"
        ].transform(X_fit)

        reducer = fitted.named_steps["reducer"]

        for index, label in enumerate(reducer.classes_):

            class_rows = encoded[
                y_fit.to_numpy() == label
            ]

            expected_mean = class_rows.mean(axis=0)

            np.testing.assert_allclose(
                reducer.means_[index],
                expected_mean,
                atol=1e-10,
            )

    # The original pipeline must remain unfitted.
    assert not hasattr(
        pipeline.named_steps["reducer"],
        "classes_",
    )