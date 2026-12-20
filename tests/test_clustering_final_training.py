"""Reproducibility tests for the approved clustering methodology."""

import numpy as np
import pytest

from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.utils.config import load_config_for_tasks
from src.clustering.train import train_model, get_common_sample


@pytest.mark.parametrize(
    "algorithm,params,expected_silhouette,expected_db,expected_sizes",
    [
        (
            "kmeans",
            {"init": "random", "n_clusters": 5, "n_init": 10},
            0.15155297157506084,
            1.7863792146222521,
            [589, 445, 2345, 766, 855]
        ),
        (
            "gmm",
            {
                "covariance_type": "tied",
                "n_components": 2,
                "reg_covar": 0.0001
            },
            0.16450407846272852,
            2.2249129096991447,
            [1026, 3974]
        ),
        (
            "agglomerative",
            {"linkage": "ward", "metric": "euclidean", "n_clusters": 2},
            0.2572069551900566,
            1.5661355022576549,
            [4549, 451]
        )
    ]
)
def test_approved_model_reproducibility(
    algorithm,
    params,
    expected_silhouette,
    expected_db,
    expected_sizes
):
    config = load_config_for_tasks(["clustering"])
    sample = get_common_sample(config)

    result = train_model(
        algorithm,
        config,
        params=params,
        adjusted=True
    )

    labels = result["labels"]
    X = result["preprocessor"].transform(sample)

    np.testing.assert_array_equal(
        result["row_ids"],
        sample.index.to_numpy()
    )

    _, counts = np.unique(labels, return_counts=True)

    assert len(labels) == 5000
    assert min(counts) >= 50

    np.testing.assert_array_equal(
        sorted(counts),
        sorted(expected_sizes)
    )

    assert silhouette_score(X, labels) == pytest.approx(
        expected_silhouette, abs=1e-8
    )

    assert davies_bouldin_score(X, labels) == pytest.approx(
        expected_db, abs=1e-8
    )
