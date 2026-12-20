
"""Shared evaluation metrics for all machine learning tasks."""

import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    silhouette_score,
    davies_bouldin_score,
)

from sklearn.utils.validation import (
    check_array,
    check_consistent_length,
)


def _as_numeric_vector(values, name: str) -> np.ndarray:
    """Validate a nonempty one-dimensional numeric array."""

    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if array.size == 0:
        raise ValueError(
            f"{name} cannot be empty."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{name} contains nonfinite values."
        )

    return array


def _undefined_metric(name: str, reason: str):
    """Report why a metric is undefined and return None."""

    warnings.warn(
        f"{name} is undefined: {reason}",
        RuntimeWarning,
        stacklevel=2,
    )

    return None


def regression_metrics(y_true, y_pred) -> dict:
    """Calculate the required regression evaluation metrics."""

    actual = _as_numeric_vector(
        y_true,
        "y_true",
    )

    predicted = _as_numeric_vector(
        y_pred,
        "y_pred",
    )

    check_consistent_length(actual, predicted)

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    mse = mean_squared_error(
        actual,
        predicted,
    )

    rmse = root_mean_squared_error(
        actual,
        predicted,
    )

    # R2 requires multiple observations and target variation.
    if len(actual) < 2:
        r2 = _undefined_metric(
            "r2",
            "at least two observations are required",
        )

    elif np.all(actual == actual[0]):
        r2 = _undefined_metric(
            "r2",
            "the actual target is constant",
        )

    else:
        r2 = float(
            r2_score(
                actual,
                predicted,
                force_finite=False,
            )
        )

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": r2,
    }


def classification_metrics(
    y_true,
    y_pred,
    y_proba,
) -> dict:
    """Calculate binary classification evaluation metrics."""

    actual = _as_numeric_vector(
        y_true,
        "y_true",
    )

    predicted = _as_numeric_vector(
        y_pred,
        "y_pred",
    )

    check_consistent_length(
        actual,
        predicted,
    )

    # The project supports binary labels only.
    if not np.isin(actual, [0, 1]).all():
        raise ValueError(
            "y_true must contain only binary labels 0 and 1."
        )

    if not np.isin(predicted, [0, 1]).all():
        raise ValueError(
            "y_pred must contain only binary labels 0 and 1."
        )

    actual = actual.astype(int)

    predicted = predicted.astype(int)

    probabilities = None

    if y_proba is not None:
        probabilities = _as_numeric_vector(
            y_proba,
            "y_proba",
        )

        check_consistent_length(
            actual,
            probabilities,
        )

        if not np.all(
            (probabilities >= 0)
            & (probabilities <= 1)
        ):
            raise ValueError(
                "Probabilities must be between 0 and 1."
            )

    accuracy = accuracy_score(
        actual,
        predicted,
    )

    precision = precision_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0,
    )

    recall = recall_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0,
    )

    f1 = f1_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    )

    if probabilities is None:
        roc_auc = _undefined_metric(
            "roc_auc",
            "class-1 probabilities were not supplied",
        )

        pr_auc = _undefined_metric(
            "pr_auc",
            "class-1 probabilities were not supplied",
        )

    else:
        if len(np.unique(actual)) < 2:
            roc_auc = _undefined_metric(
                "roc_auc",
                "both actual classes are required",
            )

        else:
            roc_auc = float(
                roc_auc_score(
                    actual,
                    probabilities,
                )
            )

        if not np.any(actual == 1):
            pr_auc = _undefined_metric(
                "pr_auc",
                "there are no positive observations",
            )

        else:
            pr_auc = float(
                average_precision_score(
                    actual,
                    probabilities,
                    pos_label=1,
                )
            )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": matrix.tolist(),
    }


def clustering_metrics(X, labels) -> dict:
    """Calculate internal metrics for a clustering partition."""

    # Clustering uses the dense transformed feature matrix.
    features = check_array(
        X,
        accept_sparse=False,
        dtype=float,
    )

    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError(
            "Cluster labels must be one-dimensional."
        )

    check_consistent_length(
        features,
        labels,
    )

    if pd.isna(labels).any():
        raise ValueError(
            "Cluster labels cannot contain missing values."
        )

    unique_labels, counts = np.unique(
        labels,
        return_counts=True,
    )

    n_clusters = int(len(unique_labels))

    n_samples = len(labels)

    cluster_sizes = {
        str(label): int(count)
        for label, count in zip(
            unique_labels,
            counts,
        )
    }

    # Internal clustering metrics require:
    # 2 <= n_clusters <= n_samples - 1.
    if n_clusters < 2 or n_clusters >= n_samples:
        reason = (
            "the partition must contain at least two "
            "clusters and fewer clusters than samples"
        )

        silhouette = _undefined_metric(
            "silhouette",
            reason,
        )

        davies_bouldin = _undefined_metric(
            "davies_bouldin",
            reason,
        )

    else:
        silhouette = float(
            silhouette_score(
                features,
                labels,
                metric="euclidean",
            )
        )

        davies_bouldin = float(
            davies_bouldin_score(
                features,
                labels,
            )
        )

    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin,
        "n_clusters": n_clusters,
        "cluster_sizes": cluster_sizes,
    }
