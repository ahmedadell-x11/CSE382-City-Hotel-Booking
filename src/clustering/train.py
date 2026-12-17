"""Clustering data preparation and model training."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.utils.config import PROJECT_ROOT
from src.data.splits import get_task_data
from src.clustering.preprocessing import build_clustering_preprocessor
from src.clustering.models import get_model


def get_common_sample(config: dict) -> pd.DataFrame:
    """Select and save the deterministic comparison sample."""

    X, _ = get_task_data("clustering", "all", config)

    settings = config["task_settings"]["clustering"]
    seed = config["project"]["random_state"]

    sample_size = min(
        settings["comparison_sample_size"],
        len(X)
    )

    sample = X.sort_index().sample(
        n=sample_size,
        replace=False,
        random_state=seed
    ).sort_index()

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    sample_indices = pd.DataFrame({
        "row_id": sample.index,
        "sample_id": "common_sample"
    })

    sample_indices.to_csv(
        output_dir / "sample_indices.csv",
        index=False,
        lineterminator="\n"
    )

    return sample


def prepare_data(
    config: dict,
    *,
    full_data: bool = False,
    adjusted: bool = False
):
    """Prepare raw and transformed clustering features."""

    if full_data:
        X, _ = get_task_data("clustering", "all", config)
        X = X.sort_index()
    else:
        X = get_common_sample(config)

    preprocessor = build_clustering_preprocessor(
        config,
        adjusted=adjusted
    )

    X_transformed = preprocessor.fit_transform(X)

    return X, X_transformed, preprocessor


def train_model(
    algorithm: str,
    config: dict,
    *,
    params: dict | None = None,
    full_data: bool = False,
    adjusted: bool = False
) -> dict:
    """Train a clustering model without supervised targets."""

    if full_data and algorithm != "kmeans":
        raise ValueError(
            "Full-data training is supported only for K-Means."
        )

    X, X_transformed, preprocessor = prepare_data(
        config,
        full_data=full_data,
        adjusted=adjusted
    )

    model = get_model(algorithm, config)

    if params is not None:
        model.set_params(**params)

    start_time = perf_counter()

    model.fit(X_transformed)

    fit_seconds = perf_counter() - start_time

    if hasattr(model, "labels_"):
        labels = model.labels_
    else:
        labels = model.predict(X_transformed)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "labels": labels,
        "row_ids": X.index.to_numpy(),
        "fit_seconds": fit_seconds,
        "scope": "cluster_full" if full_data else "cluster_sample"
    }

def fit_full_kmeans(config: dict) -> dict:
    """Refit the selected K-Means configuration on all eligible bookings."""

    import json
    import joblib
    import numpy as np

    from sklearn.pipeline import Pipeline

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    search_results = json.loads(
        (output_dir / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    kmeans_search = next(
        record for record in search_results
        if record["model"] == "kmeans"
    )

    best_params = kmeans_search["best_params"]

    if not best_params or kmeans_search["best_cv_score"] is None:
        raise ValueError(
            "No valid optimized K-Means configuration."
        )

    print("Selected parameters:", best_params)
    print("Training K-Means on all eligible bookings...")

    result = train_model(
        "kmeans",
        config,
        params=best_params,
        full_data=True
    )

    # Combine the fitted preprocessing and fitted estimator.
    pipeline = Pipeline([
        ("preprocess", result["preprocessor"]),
        ("model", result["model"])
    ])

    artifact_dir = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
        / "clustering"
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = artifact_dir / "kmeans.joblib"

    joblib.dump(pipeline, artifact_path)

    # Reload and verify the saved pipeline.
    loaded_pipeline = joblib.load(artifact_path)

    sample = get_common_sample(config)

    original_predictions = pipeline.predict(sample)
    loaded_predictions = loaded_pipeline.predict(sample)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions
    )

    labels, counts = np.unique(
        result["labels"],
        return_counts=True
    )

    print("\nFull-data K-Means results:")
    print("Number of bookings:", len(result["labels"]))
    print("Number of clusters:", len(labels))
    print("Cluster sizes:", dict(zip(labels.tolist(), counts.tolist())))
    print("Training time:", result["fit_seconds"])
    print("Artifact:", artifact_path)
    print("Artifact reload verification passed.")

    return result