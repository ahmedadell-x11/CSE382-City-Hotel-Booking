"""Tests for clustering implementation and experimental integrity."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.data.splits import get_task_data
from src.clustering.models import get_model
from src.clustering.train import train_model


@pytest.fixture(scope="module")
def config():
    return load_config_for_tasks(["clustering"])


@pytest.fixture(scope="module")
def output_dir(config):
    return (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )


@pytest.fixture(scope="module")
def artifact_dir(config):
    return (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
        / "clustering"
    )


@pytest.fixture(scope="module")
def raw_features(config):
    X, y = get_task_data(
        "clustering",
        "all",
        config
    )

    assert y is None

    return X


@pytest.fixture(scope="module")
def sample(raw_features, output_dir):
    indices = pd.read_csv(
        output_dir / "sample_indices.csv"
    )

    return raw_features.loc[
        indices["row_id"].tolist()
    ]


@pytest.fixture(scope="module")
def assignments(output_dir):
    return pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )


def test_clustering_feature_schema(config, raw_features):
    """Clustering must not contain supervised outcomes."""

    settings = config["task_settings"]["clustering"]

    expected = (
        settings["numeric_features"]
        + settings["categorical_features"]
    )

    assert len(expected) == 14
    assert list(raw_features.columns) == expected

    forbidden = {
        "ADR",
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "row_id"
    }

    assert forbidden.isdisjoint(raw_features.columns)


@pytest.mark.parametrize(
    "algorithm,expected_type",
    [
        ("kmeans", KMeans),
        ("gmm", GaussianMixture),
        ("agglomerative", AgglomerativeClustering)
    ]
)
def test_model_factory(config, algorithm, expected_type):
    model = get_model(algorithm, config)

    assert isinstance(model, expected_type)


def test_unknown_algorithm_rejected(config):
    with pytest.raises(ValueError):
        get_model("unknown_algorithm", config)


@pytest.mark.parametrize(
    "algorithm",
    ["gmm", "agglomerative"]
)
def test_unsupported_full_data_training(config, algorithm):
    with pytest.raises(ValueError):
        train_model(
            algorithm,
            config,
            full_data=True
        )


def test_common_sample_reproducibility(
    config,
    raw_features,
    sample
):
    """Check the exact deterministic sampling protocol."""

    settings = config["task_settings"]["clustering"]

    sample_size = min(
        settings["comparison_sample_size"],
        len(raw_features)
    )

    expected = (
        raw_features.sort_index()
        .sample(
            n=sample_size,
            replace=False,
            random_state=config["project"]["random_state"]
        )
        .sort_index()
    )

    assert sample.index.is_unique
    assert sample.index.is_monotonic_increasing

    pd.testing.assert_frame_equal(sample, expected)


def test_sample_hash(output_dir):
    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    results = pd.read_csv(
        output_dir / "results.csv"
    )

    assert results["split_hash"].eq(sample_hash).all()

    searches = json.loads(
        (output_dir / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    assert all(
        search["split_hash"] == sample_hash
        for search in searches
    )


def test_official_search_coverage(config, output_dir):
    """Ensure every configured parameter combination is recorded."""

    settings = config["task_settings"]["clustering"]

    searches = json.loads(
        (output_dir / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(searches) == 3

    for search in searches:

        algorithm = search["model"]

        expected = {
            json.dumps(params, sort_keys=True)
            for params in ParameterGrid(
                settings["search_spaces"][algorithm]
            )
        }

        actual = {
            json.dumps(candidate["params"], sort_keys=True)
            for candidate in search["candidates"]
        }

        assert actual == expected
        assert len(search["candidates"]) == len(expected)


def test_search_selection_integrity(config, output_dir):
    """Validate rejection rules and best-candidate selection."""

    settings = config["task_settings"]["clustering"]

    searches = json.loads(
        (output_dir / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    supplementary = json.loads(
        (
            output_dir
            / "hierarchical_cosine_search.json"
        ).read_text(encoding="utf-8")
    )

    minimum_fraction = settings["min_cluster_fraction"]

    for search in searches + [supplementary]:

        valid = []

        for candidate in search["candidates"]:

            if candidate["status"] == "failed":

                assert candidate["reason"]
                continue

            assert candidate["status"] == "ok"

            metrics = candidate["metrics"]

            sizes = list(
                metrics["cluster_sizes"].values()
            )

            assert metrics["n_clusters"] >= 2
            assert metrics["n_clusters"] < sum(sizes)
            assert sum(sizes) == 5000

            assert (
                min(sizes) / sum(sizes)
                >= minimum_fraction
            )

            assert np.isfinite(metrics["silhouette"])
            assert np.isfinite(metrics["davies_bouldin"])

            valid.append(candidate)

        if not valid:

            assert search["best_params"] == {}
            assert search["best_cv_score"] is None

            continue

        expected = min(
            valid,
            key=lambda candidate: (
                -candidate["metrics"]["silhouette"],
                candidate["metrics"]["davies_bouldin"],
                json.dumps(
                    candidate["params"],
                    sort_keys=True
                )
            )
        )

        assert search["best_params"] == expected["params"]

        assert search["best_cv_score"] == pytest.approx(
            expected["metrics"]["silhouette"]
        )


def test_approved_hierarchical_results(output_dir):
    from src.clustering.selection import selection_record

    comparison = pd.read_csv(output_dir / "comparison_summary.csv")
    results = pd.read_csv(output_dir / "results.csv")

    searches = json.loads(
        (output_dir / "search_results.json").read_text(encoding="utf-8")
    )

    selection = json.loads(
        (output_dir / "model_selection.json").read_text(encoding="utf-8")
    )

    assert len(comparison) == 6
    assert comparison["status"].eq("accepted").all()
    assert len(results) == 7
    assert results["preprocessing"].eq(
        "schema_v1:adjusted:dense"
    ).all()

    assert selection["preprocessing"] == "schema_v1:adjusted:dense"

    assert selection["selections"] == [
        selection_record(search)
        for search in searches
    ]

    checksum = hashlib.sha256(
        json.dumps(
            searches,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False
        ).encode("utf-8")
    ).hexdigest()

    assert selection["search_results_canonical_sha256"] == checksum

    row = comparison[
        (comparison["algorithm"] == "agglomerative")
        & (comparison["configuration"] == "tuned")
    ].iloc[0]

    params = json.loads(row["parameters"])

    assert row["status"] == "accepted"
    assert row["smallest_cluster"] >= 50
    assert params["linkage"] == "ward"
    assert params["metric"] == "euclidean"
    assert params["n_clusters"] == 2

    hierarchy = next(
        record for record in selection["selections"]
        if record["algorithm"] == "agglomerative"
    )

    assert hierarchy["search_winner_parameters"]["linkage"] == "complete"
    assert hierarchy["selected_parameters"]["linkage"] == "ward"

    assert row["silhouette"] == pytest.approx(
        hierarchy["selected_metrics"]["silhouette"]
    )

    historical = pd.read_csv(
        output_dir / "original_methodology"
        / "hierarchical_cosine_assignments.csv"
    )

    assert len(historical) == 5000
    assert historical["row_id"].is_unique


def test_common_sample_assignments(assignments, sample):
    common = assignments[
        assignments["sample_id"] == "common_sample"
    ]

    groups = common.groupby([
        "algorithm",
        "configuration"
    ])

    assert groups.ngroups == 6

    for _, group in groups:

        assert len(group) == len(sample)

        assert group["row_id"].is_unique

        assert set(group["row_id"]) == set(sample.index)


def test_full_data_assignments(
    assignments,
    raw_features,
    output_dir
):
    full = assignments[
        assignments["sample_id"] == "full_data"
    ]

    summary = json.loads(
        (output_dir / "full_kmeans_summary.json")
        .read_text(encoding="utf-8")
    )

    assert full["row_id"].is_unique

    assert set(full["row_id"]) == set(raw_features.index)

    assert len(full) == summary["training_rows"]

    sizes = {
        str(label): int(size)
        for label, size in full["label"].value_counts().items()
    }

    assert sizes == summary["full_cluster_sizes"]

    assert summary["evaluation_rows"] == 5000

    assert sum(
        summary["sample_metrics"]["cluster_sizes"].values()
    ) == 5000


def test_cluster_profiles(assignments, output_dir):
    profiles = pd.read_csv(
        output_dir / "cluster_profiles.csv"
    )

    keys = [
        "algorithm",
        "configuration",
        "sample_id",
        "label"
    ]

    expected_sizes = (
        assignments.groupby(keys)
        .size()
        .sort_index()
    )

    actual_sizes = (
        profiles.groupby(keys)["size"]
        .first()
        .sort_index()
    )

    pd.testing.assert_series_equal(
        expected_sizes,
        actual_sizes,
        check_names=False
    )

    categorical = profiles[
        profiles["statistic"].str.startswith("proportion:")
    ]

    proportions = categorical.groupby(
        keys + ["feature"]
    )["value"].sum()

    np.testing.assert_allclose(
        proportions.to_numpy(),
        1.0
    )


@pytest.fixture(scope="module")
def fitted_artifacts(artifact_dir):
    """Load locally generated artifacts when available."""

    names = [
        "preprocessor",
        "kmeans",
        "gmm",
        "agglomerative",
        "pca_2d"
    ]

    paths = {
        name: artifact_dir / f"{name}.joblib"
        for name in names
    }

    if not any(path.exists() for path in paths.values()):
        pytest.skip(
            "Local artifacts must be regenerated before reload tests."
        )

    for path in paths.values():
        assert path.is_file(), f"Missing artifact: {path}"

    return {
        name: joblib.load(path)
        for name, path in paths.items()
    }


def test_preprocessor_reload(fitted_artifacts, sample):
    preprocessor = fitted_artifacts["preprocessor"]

    transformed = preprocessor.transform(sample)

    assert transformed.shape[0] == len(sample)
    assert np.isfinite(transformed).all()


def test_kmeans_pipeline_reload(
    fitted_artifacts,
    raw_features,
    assignments
):
    from src.clustering.preprocessing import AdjustedClusteringPreprocessor

    pipeline = fitted_artifacts["kmeans"]

    assert isinstance(
        pipeline.named_steps["preprocess"],
        AdjustedClusteringPreprocessor
    )
    assert pipeline.named_steps["model"].n_clusters == 5

    predictions = pipeline.predict(raw_features)

    expected = (
        assignments[
            assignments["sample_id"] == "full_data"
        ]
        .set_index("row_id")
        .reindex(raw_features.index)["label"]
        .to_numpy()
    )

    np.testing.assert_array_equal(
        predictions,
        expected
    )


def test_gmm_reload(
    fitted_artifacts,
    sample,
    assignments
):
    preprocessor = fitted_artifacts["preprocessor"]
    model = fitted_artifacts["gmm"]

    transformed = preprocessor.transform(sample)

    predictions = model.predict(transformed)

    expected = (
        assignments[
            (assignments["algorithm"] == "gmm")
            & (assignments["configuration"] == "tuned")
            & (assignments["sample_id"] == "common_sample")
        ]
        .set_index("row_id")
        .reindex(sample.index)["label"]
        .to_numpy()
    )

    assert model.converged_

    np.testing.assert_array_equal(
        predictions,
        expected
    )

    probabilities = model.predict_proba(transformed)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_hierarchical_reload(
    fitted_artifacts,
    sample,
    assignments
):
    model = fitted_artifacts["agglomerative"]

    expected = (
        assignments[
            (assignments["algorithm"] == "agglomerative")
            & (assignments["configuration"] == "tuned")
            & (assignments["sample_id"] == "common_sample")
        ]
        .set_index("row_id")
        .reindex(sample.index)["label"]
        .to_numpy()
    )

    np.testing.assert_array_equal(model.labels_, expected)

    assert model.linkage == "ward"
    assert model.metric == "euclidean"
    assert model.n_clusters == 2
    assert not hasattr(model, "predict")


def test_pca_reload(fitted_artifacts, sample):
    preprocessor = fitted_artifacts["preprocessor"]

    pca = fitted_artifacts["pca_2d"]

    transformed = preprocessor.transform(sample)

    projected = pca.transform(transformed)

    assert projected.shape == (len(sample), 2)

    assert np.isfinite(projected).all()

    assert 0 < pca.explained_variance_ratio_.sum() <= 1