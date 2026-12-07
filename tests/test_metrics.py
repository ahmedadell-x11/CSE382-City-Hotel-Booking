
"""Automated tests for shared evaluation metrics."""

import json

import numpy as np
import pytest

from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics,
    clustering_metrics,
)


def test_regression_metrics():
    result = regression_metrics(
        [100, 150, 200],
        [110, 130, 200],
    )

    assert result["mae"] == pytest.approx(10.0)

    assert result["mse"] == pytest.approx(
        500 / 3
    )

    assert result["rmse"] == pytest.approx(
        np.sqrt(500 / 3)
    )

    assert result["r2"] == pytest.approx(0.9)


def test_perfect_regression():
    result = regression_metrics(
        [10, 20, 30],
        [10, 20, 30],
    )

    assert result["mae"] == 0.0
    assert result["mse"] == 0.0
    assert result["rmse"] == 0.0
    assert result["r2"] == 1.0


def test_constant_regression_target():
    with pytest.warns(
        RuntimeWarning,
        match="r2 is undefined",
    ):
        result = regression_metrics(
            [100, 100, 100],
            [90, 100, 110],
        )

    assert result["r2"] is None


def test_single_regression_observation():
    with pytest.warns(RuntimeWarning):
        result = regression_metrics(
            [100],
            [110],
        )

    assert result["mae"] == 10
    assert result["r2"] is None


def test_classification_metrics():
    result = classification_metrics(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.1, 0.8, 0.4, 0.9],
    )

    assert result["accuracy"] == pytest.approx(0.5)

    assert result["precision"] == pytest.approx(0.5)

    assert result["recall"] == pytest.approx(0.5)

    assert result["f1"] == pytest.approx(0.5)

    assert result["roc_auc"] == pytest.approx(0.75)

    assert result["pr_auc"] == pytest.approx(5 / 6)

    assert result["confusion_matrix"] == [
        [1, 1],
        [1, 1],
    ]


def test_perfect_classification():
    result = classification_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    for metric in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ):
        assert result[metric] == 1.0


def test_classification_zero_division():
    result = classification_metrics(
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [0.1, 0.2, 0.3, 0.4],
    )

    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1"] == 0


def test_classification_single_class():
    with pytest.warns(RuntimeWarning):
        result = classification_metrics(
            [0, 0, 0],
            [0, 0, 0],
            [0.1, 0.2, 0.3],
        )

    assert result["roc_auc"] is None
    assert result["pr_auc"] is None

    assert result["confusion_matrix"] == [
        [3, 0],
        [0, 0],
    ]


def test_classification_missing_probabilities():
    with pytest.warns(RuntimeWarning):
        result = classification_metrics(
            [0, 1],
            [0, 1],
            None,
        )

    assert result["accuracy"] == 1.0
    assert result["roc_auc"] is None
    assert result["pr_auc"] is None


def test_clustering_metrics():
    X = np.array([
        [0.0],
        [1.0],
        [10.0],
        [11.0],
    ])

    labels = [0, 0, 1, 1]

    result = clustering_metrics(
        X,
        labels,
    )

    assert result["n_clusters"] == 2

    assert result["cluster_sizes"] == {
        "0": 2,
        "1": 2,
    }

    assert result["silhouette"] > 0.8

    assert result["davies_bouldin"] == pytest.approx(
        0.1
    )


@pytest.mark.parametrize(
    "labels",
    [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
    ],
)
def test_degenerate_clustering(labels):
    X = np.array([
        [0.0],
        [1.0],
        [10.0],
        [11.0],
    ])

    with pytest.warns(RuntimeWarning):
        result = clustering_metrics(
            X,
            labels,
        )

    assert result["silhouette"] is None

    assert result["davies_bouldin"] is None


@pytest.mark.parametrize(
    "actual, predicted",
    [
        ([], []),
        ([1, 2], [1]),
        ([1, np.nan], [1, 2]),
        ([1, 2], [1, np.inf]),
        ([[1, 2]], [[1, 2]]),
    ],
)
def test_invalid_regression_inputs(
    actual,
    predicted,
):
    with pytest.raises(ValueError):
        regression_metrics(
            actual,
            predicted,
        )


def test_invalid_classification_labels():
    with pytest.raises(
        ValueError,
        match="binary labels",
    ):
        classification_metrics(
            [0, 2],
            [0, 1],
            [0.2, 0.8],
        )


def test_invalid_probabilities():
    with pytest.raises(
        ValueError,
        match="Probabilities",
    ):
        classification_metrics(
            [0, 1],
            [0, 1],
            [-0.1, 1.2],
        )


def test_clustering_label_length():
    with pytest.raises(ValueError):
        clustering_metrics(
            [[0.0], [1.0], [2.0]],
            [0, 1],
        )


def test_metrics_are_json_serializable():
    results = {
        "regression": regression_metrics(
            [10, 20, 30],
            [12, 18, 29],
        ),
        "classification": classification_metrics(
            [0, 1],
            [0, 1],
            [0.1, 0.9],
        ),
        "clustering": clustering_metrics(
            [[0.0], [1.0], [10.0], [11.0]],
            [0, 0, 1, 1],
        ),
    }

    serialized = json.dumps(
        results,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored == results
