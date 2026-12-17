"""Tests for the approved clustering model-selection policy."""

import hashlib
import json

from copy import deepcopy
from pathlib import Path

import pytest

from src.clustering.selection import (
    select_candidate,
    selection_record,
)

from src.utils.config import PROJECT_ROOT


ROOT = PROJECT_ROOT / "outputs" / "clustering"


@pytest.fixture(scope="module")
def searches():

    path = (
        ROOT / "exploratory_comparison"
        / "adjusted_search_results.json"
    )

    records = json.loads(
        path.read_text(encoding="utf-8")
    )

    return {
        record["algorithm"]: {
            **record,
            "model": record["algorithm"],
            "split_hash": record["sample_hash"],
            "best_cv_score": record["best_score"]
        }
        for record in records
    }


@pytest.mark.parametrize(
    "algorithm",
    ["kmeans", "gmm", "agglomerative"]
)
def test_approved_selection(searches, algorithm):

    search = deepcopy(searches[algorithm])
    original = deepcopy(search)

    result = selection_record(search)

    assert search == original

    expected = {
        "kmeans": {
            "init": "random",
            "n_clusters": 5,
            "n_init": 10
        },
        "gmm": {
            "covariance_type": "tied",
            "n_components": 2,
            "reg_covar": 0.0001
        },
        "agglomerative": {
            "linkage": "ward",
            "metric": "euclidean",
            "n_clusters": 2
        }
    }

    assert result["selected_parameters"] == expected[algorithm]

    sizes = result["selected_metrics"]["cluster_sizes"]

    assert sum(sizes.values()) == 5000
    assert min(sizes.values()) >= 50

    if algorithm == "agglomerative":

        assert result["search_winner_parameters"] == {
            "linkage": "complete",
            "metric": "manhattan",
            "n_clusters": 2
        }

        assert (
            result["selected_metrics"]["silhouette"]
            < result["search_winner_silhouette"]
        )

    else:

        assert result["selected_parameters"] == (
            search["best_params"]
        )


@pytest.mark.parametrize(
    "algorithm",
    ["kmeans", "gmm", "agglomerative"]
)
def test_rejected_candidate_protection(searches, algorithm):

    search = deepcopy(searches[algorithm])

    selected = select_candidate(search)

    for candidate in search["candidates"]:

        if candidate["params"] == selected["params"]:
            candidate["status"] = "failed"

    with pytest.raises(
        ValueError,
        match="Approved configuration unavailable"
    ):
        select_candidate(search)


def test_original_experiment_archive():

    archive = ROOT / "original_methodology"

    manifest = json.loads(
        (archive / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["source_revision"] == "b5ed7d9"
    assert len(manifest["files"]) == 13

    for filename, expected_hash in manifest["files"].items():

        path = archive / filename

        assert path.is_file()

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert actual_hash == expected_hash, filename
