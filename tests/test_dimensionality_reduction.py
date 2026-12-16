"""Tests for PCA, LDA, and controlled dimensionality reduction experiments."""

import numpy as np
import pandas as pd
import pytest
from src.features import analysis as analysis_module
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from src.features import experiments as experiment_module
from src.features import pca as pca_module

from src.features.lda import (
    build_lda,
    build_lda_pipeline,
)

from src.features.pca import (
    build_pca,
    build_pca_pipeline,
    check_dense_memory,
    estimate_dense_bytes,
    summarize_pca,
)

from src.utils.config import load_config_for_tasks


# ============================================================
# SHARED FIXTURES
# ============================================================


@pytest.fixture
def reduction_config():
    """Load regression and dimensionality reduction settings."""

    return load_config_for_tasks([
        "regression",
        "dimensionality_reduction",
    ])


@pytest.fixture
def synthetic_data(reduction_config):
    """Create deterministic booking features and a regression target."""

    settings = reduction_config["task_settings"]["regression"]

    rng = np.random.default_rng(42)
    n_samples = 100
    values = {}

    for column in settings["numeric_features"]:
        values[column] = rng.integers(
            1, 30, n_samples
        ).astype(float)

    for column in settings["categorical_features"]:
        values[column] = np.where(
            np.arange(n_samples) % 2,
            "A",
            "B",
        )

    X = pd.DataFrame(values)

    y = 50 + 2 * X["LeadTime"] + rng.normal(0, 3, n_samples)

    return X, y


@pytest.fixture
def lda_config(reduction_config):
    """Use the shared supervised feature schema in isolated LDA tests."""

    regression = reduction_config["task_settings"]["regression"]

    reduction_config["task_settings"]["classification"] = {
        "numeric_features": list(regression["numeric_features"]),
        "categorical_features": list(regression["categorical_features"]),
    }

    return reduction_config


@pytest.fixture
def binary_data(synthetic_data):
    """Create binary labels for synthetic classification tests."""

    X, y = synthetic_data

    labels = (y > y.median()).astype(int)

    return X, labels


# ============================================================
# PCA AND DENSE MEMORY PROTECTION — 8 TESTS
# ============================================================


def test_pca_constructor(reduction_config):
    reducer = build_pca(reduction_config)

    assert isinstance(reducer, PCA)
    assert reducer.n_components == 0.95
    assert reducer.svd_solver == "full"
    assert not hasattr(reducer, "components_")


def test_dense_memory_estimation():
    assert estimate_dense_bytes(100, 20) == 16000


def test_memory_limit(monkeypatch):
    monkeypatch.setattr(
        pca_module,
        "MAX_DENSE_BYTES",
        100,
    )

    with pytest.raises(MemoryError):
        check_dense_memory(100, 20)


def test_pca_pipeline(reduction_config, synthetic_data):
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

    assert summary["n_components"] <= summary["original_features"]
    assert summary["total_explained_variance"] >= 0.95


def test_pca_pipeline_cloneable(reduction_config):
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

        encoded = fitted.named_steps["preprocess"].transform(X_fit)

        reducer = fitted.named_steps["reducer"]

        # PCA must learn its mean from the current training fold only.
        np.testing.assert_allclose(
            reducer.mean_,
            encoded.mean(axis=0),
            atol=1e-10,
        )

        assert reducer.explained_variance_ratio_.sum() >= 0.95

    # Cross-validation must leave the original pipeline unfitted.
    assert not hasattr(
        pipeline.named_steps["reducer"],
        "components_",
    )


# ============================================================
# LDA — 7 TESTS
# ============================================================


def test_lda_constructor(lda_config):
    reducer = build_lda(lda_config)

    assert isinstance(reducer, LinearDiscriminantAnalysis)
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

    encoded = pipeline.named_steps["preprocess"].transform(X)

    reduced = pipeline.named_steps["reducer"].transform(encoded)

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

        encoded = fitted.named_steps["preprocess"].transform(X_fit)

        reducer = fitted.named_steps["reducer"]

        # LDA must learn class means from the training fold only.
        for index, label in enumerate(reducer.classes_):

            class_rows = encoded[y_fit.to_numpy() == label]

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


# ============================================================
# EXPERIMENT INFRASTRUCTURE AND INTEGRITY — 4 TESTS
# ============================================================


def test_regression_experiment_records(
    reduction_config,
    synthetic_data,
    tmp_path,
    monkeypatch,
):
    X, y = synthetic_data

    X_train = X.iloc[:80]
    y_train = y.iloc[:80]

    X_validation = X.iloc[80:]
    y_validation = y.iloc[80:]

    reduction_config["paths"]["outputs"] = str(tmp_path)
    reduction_config["evaluation"]["n_jobs"] = 1

    requested_splits = []

    def fake_get_task_data(task, split, config):
        assert task == "regression"

        requested_splits.append(split)

        if split == "train":
            return X_train, y_train

        if split == "validation":
            return X_validation, y_validation

        pytest.fail("Unauthorized partition requested.")

    def fake_load_splits(config):
        return {
            "train": pd.DataFrame({
                "row_id": X_train.index,
                "cv_fold": np.arange(80) % 5,
            }),
            "validation": pd.DataFrame({
                "row_id": X_validation.index,
            }),
            "manifest": {
                "split_hash": "a" * 64,
            },
        }

    monkeypatch.setattr(
        experiment_module,
        "get_task_data",
        fake_get_task_data,
    )

    monkeypatch.setattr(
        experiment_module,
        "load_splits",
        fake_load_splits,
    )

    records = experiment_module.run_task_experiments(
        "regression",
        reduction_config,
    )

    assert len(records) == 4

    assert {
        record["representation"]
        for record in records
    } == {"original", "pca"}

    assert {
        record["evaluation_split"]
        for record in records
    } == {"cv", "validation"}

    assert len({
        record["experiment_id"]
        for record in records
    }) == 4

    assert requested_splits == [
        "train",
        "validation",
    ]

    for record in records:
        assert record["metrics"]["mae"] >= 0
        assert record["split_hash"] == "a" * 64
        assert record["task"] == "dimensionality_reduction"


def test_experiments_require_test_lock(reduction_config):
    reduction_config["evaluation"]["final_test_locked"] = False

    with pytest.raises(PermissionError):
        experiment_module.run_task_experiments(
            "regression",
            reduction_config,
        )


def test_aggregate_fold_metrics():
    folds = [
        {
            "f1": 0.4,
            "confusion_matrix": [[10, 2], [3, 5]],
        },
        {
            "f1": 0.6,
            "confusion_matrix": [[8, 4], [1, 7]],
        },
    ]

    result = experiment_module.aggregate_fold_metrics(folds)

    assert result["f1"] == pytest.approx(0.5)

    assert result["confusion_matrix"] == [
        [18, 6],
        [4, 12],
    ]


def test_experiments_respect_frozen_selection(
    reduction_config,
    tmp_path,
):
    reduction_config["paths"]["outputs"] = str(tmp_path)

    directory = tmp_path / "regression"
    directory.mkdir()

    (directory / "selection.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(PermissionError):
        experiment_module.run_task_experiments(
            "regression",
            reduction_config,
        )
        # ============================================================
# PCA TRAINING ANALYSIS
# ============================================================


def test_training_pca_analysis(
    reduction_config,
    synthetic_data,
    tmp_path,
    monkeypatch,
):
    X, y = synthetic_data

    reduction_config["paths"]["outputs"] = str(tmp_path)

    requested_splits = []

    def fake_get_task_data(task, split, config):
        assert task == "regression"

        requested_splits.append(split)

        assert split == "train"

        return X, y

    def fake_load_splits(config):
        return {
            "train": pd.DataFrame({
                "row_id": X.index,
            }),
            "manifest": {
                "split_hash": "a" * 64,
            },
        }

    monkeypatch.setattr(
        analysis_module,
        "get_task_data",
        fake_get_task_data,
    )

    monkeypatch.setattr(
        analysis_module,
        "load_splits",
        fake_load_splits,
    )

    summary = analysis_module.analyze_training_pca(
        "regression",
        reduction_config,
    )

    assert requested_splits == ["train"]

    assert summary["scope"] == "train"

    assert summary["training_samples"] == len(X)

    assert summary["total_explained_variance"] >= 0.95

    assert (
        1 <= summary["n_components"]
        <= summary["original_features"]
    )

    expected_reduction = (
        (
            summary["original_features"]
            - summary["n_components"]
        )
        / summary["original_features"]
        * 100
    )

    assert summary[
        "dimensionality_reduction_percentage"
    ] == pytest.approx(expected_reduction)

    assert summary["split_hash"] == "a" * 64


def test_save_pca_analysis(
    reduction_config,
    synthetic_data,
    tmp_path,
):
    import json

    X, y = synthetic_data

    pipeline = build_pca_pipeline(
        "regression",
        Ridge(),
        reduction_config,
    )

    pipeline.fit(X, y)

    summary = summarize_pca(pipeline)

    summary.update({
        "task": "regression",
        "model": "ridge",
        "pca_variance_target": 0.95,
    })

    analysis_module.save_pca_analysis(
        summary,
        tmp_path,
    )

    summary_path = tmp_path / "reduction_summary.json"

    figure_path = tmp_path / "explained_variance.png"

    assert summary_path.is_file()

    assert figure_path.is_file()

    assert figure_path.stat().st_size > 0

    saved = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    assert saved == summary