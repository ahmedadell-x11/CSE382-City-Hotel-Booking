"""Approved clustering model-selection policy."""

from copy import deepcopy

import numpy as np


WARD_PARAMETERS = {
    "linkage": "ward",
    "metric": "euclidean",
    "n_clusters": 2
}


def select_candidate(search):

    """Select the final model without changing the search winner."""

    algorithm = search["model"]

    if algorithm not in {
        "kmeans",
        "gmm",
        "agglomerative"
    }:
        raise ValueError("Unknown clustering algorithm.")

    if not search["best_params"]:
        raise ValueError(
            f"No accepted search winner for {algorithm}."
        )

    if algorithm == "agglomerative":

        selected_params = WARD_PARAMETERS

    else:

        selected_params = search["best_params"]

    matches = [
        candidate
        for candidate in search["candidates"]
        if candidate["params"] == selected_params
        and candidate["status"] == "ok"
    ]

    if len(matches) != 1:

        raise ValueError(
            f"Approved configuration unavailable for {algorithm}."
        )

    selected = matches[0]

    metrics = selected["metrics"]

    if not np.isfinite(metrics["silhouette"]):
        raise ValueError("Invalid selected Silhouette.")

    if not np.isfinite(metrics["davies_bouldin"]):
        raise ValueError("Invalid selected Davies-Bouldin.")

    sizes = metrics["cluster_sizes"]

    total = sum(sizes.values())

    if (
        len(sizes) < 2
        or total <= 0
        or min(sizes.values()) / total < 0.01
    ):
        raise ValueError(
            "Selected model violates cluster-size constraints."
        )

    return deepcopy(selected)


def selection_record(search):

    """Record the search winner and approved final selection."""

    candidate = select_candidate(search)

    return {
        "algorithm": search["model"],
        "sample_hash": search["split_hash"],
        "search_winner_parameters": search["best_params"],
        "search_winner_silhouette": search["best_cv_score"],
        "selected_parameters": candidate["params"],
        "selected_metrics": candidate["metrics"],
        "selection_policy": (
            "approved_stability_supported"
            if search["model"] == "agglomerative"
            else "maximum_accepted_silhouette"
        )
    }
