"""Tests for supplementary clustering investigations."""

import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterGrid

from src.clustering.assess_stability import compare_partitions
from src.clustering.explore_preprocessing import (
    alternative_representation,
    load_experiment_sample,
)
from src.preprocessing.pipelines import build_preprocessor
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


ROOT = PROJECT_ROOT / "outputs" / "clustering"


def test_adjusted_preprocessing():

    config = load_config_for_tasks(["clustering"])
    settings = config["task_settings"]["clustering"]

    sample, _ = load_experiment_sample(config)

    preprocessor = build_preprocessor(
        "clustering",
        config,
        scale_numeric=True,
        dense_output=True
    )

    preprocessor.fit(sample)

    original, adjusted = alternative_representation(
        sample,
        preprocessor,
        settings["numeric_features"]
    )

    assert len(sample) == 5000
    assert sample.shape[1] == 14
    assert original.shape == adjusted.shape
    assert np.isfinite(adjusted).all()

    names = list(preprocessor.get_feature_names_out())

    imputer = (
        preprocessor.named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    imputed = pd.DataFrame(
        imputer.transform(sample[settings["numeric_features"]]),
        columns=settings["numeric_features"]
    )

    changed = {
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "Babies"
    }

    for index, name in enumerate(names):

        feature = name.removeprefix("numeric__")

        if feature in changed:

            expected = imputed[feature].to_numpy()

            if feature != "Babies":
                expected = np.log1p(expected)

            np.testing.assert_allclose(
                adjusted[:, index],
                expected
            )

        else:

            np.testing.assert_allclose(
                original[:, index],
                adjusted[:, index]
            )


def test_partition_label_invariance():

    reference = pd.Series(
        [0, 0, 1, 1],
        index=[10, 20, 30, 40]
    )

    current = pd.Series(
        [1, 1, 0, 0],
        index=[10, 20, 30, 40]
    )

    overlap, ari, matches = compare_partitions(
        reference,
        current
    )

    assert overlap == 4
    assert np.isclose(ari, 1.0)
    assert len(matches) == 2

    assert all(
        np.isclose(match["jaccard"], 1.0)
        for match in matches
    )


def test_supplementary_sample_identity():

    expected = hashlib.sha256(
        (ROOT / "sample_indices.csv").read_bytes()
    ).hexdigest()

    for path in [
        ROOT / "exploratory_preprocessing" / "sample_hash.txt",
        ROOT / "exploratory_stability" / "reference_sample_hash.txt",
        ROOT / "exploratory_comparison" / "sample_hash.txt"
    ]:

        assert path.read_text().strip() == expected


def test_complete_adjusted_search_spaces():

    config = load_config_for_tasks(["clustering"])
    settings = config["task_settings"]["clustering"]

    searches = json.loads(
        (
            ROOT / "exploratory_comparison"
            / "adjusted_search_results.json"
        ).read_text()
    )

    expected_counts = {
        "kmeans": 28,
        "gmm": 28,
        "agglomerative": 42
    }

    assert len(searches) == 3

    for search in searches:

        algorithm = search["algorithm"]
        candidates = search["candidates"]

        assert len(candidates) == expected_counts[algorithm]

        expected = {
            json.dumps(params, sort_keys=True)
            for params in ParameterGrid(
                settings["search_spaces"][algorithm]
            )
        }

        actual = {
            json.dumps(c["params"], sort_keys=True)
            for c in candidates
        }

        assert actual == expected

        for candidate in candidates:

            if candidate["status"] == "ok":

                sizes = candidate["metrics"]["cluster_sizes"]

                assert sum(sizes.values()) == 5000
                assert min(sizes.values()) >= 50

                assert np.isfinite(
                    candidate["metrics"]["silhouette"]
                )


def test_adjusted_comparison_assignments():

    folder = ROOT / "exploratory_comparison"

    assignments = pd.read_csv(
        folder / "adjusted_assignments.csv"
    )

    comparison = pd.read_csv(
        folder / "adjusted_comparison.csv"
    )

    expected_ids = set(
        pd.read_csv(ROOT / "sample_indices.csv")["row_id"]
    )

    assert len(comparison) == 7
    assert len(assignments) == 35000

    for _, record in comparison.iterrows():

        group = assignments[
            (assignments["algorithm"] == record["algorithm"])
            & (
                assignments["configuration"]
                == record["configuration"]
            )
        ]

        assert len(group) == 5000
        assert group["row_id"].is_unique
        assert set(group["row_id"]) == expected_ids

        actual_sizes = {
            str(label): int(count)
            for label, count
            in group["label"].value_counts().items()
        }

        assert actual_sizes == json.loads(
            record["cluster_sizes"]
        )


def test_stability_experiment_completeness():

    runs = pd.read_csv(
        ROOT / "exploratory_stability"
        / "stability_runs.csv"
    )

    assert len(runs) == 33
    assert runs["candidate"].nunique() == 3

    for _, group in runs.groupby("candidate"):

        assert len(group) == 11

        assert group["sample_type"].value_counts().to_dict() == {
            "independent": 5,
            "reference_subsample": 5,
            "reference": 1
        }

        reference = group[
            group["sample_type"] == "reference"
        ].iloc[0]

        assert np.isclose(
            reference["ari_to_reference"], 1.0
        )

    accepted = runs[runs["accepted"]]

    assert (
        accepted["min_cluster_fraction"] >= 0.01
    ).all()
