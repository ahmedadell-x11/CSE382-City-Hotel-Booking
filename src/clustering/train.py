"""Clustering data preparation and model training."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.utils.config import PROJECT_ROOT
from src.data.splits import get_task_data
from src.preprocessing.pipelines import build_preprocessor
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


def prepare_data(config: dict, *, full_data: bool = False):
    """Prepare raw and transformed clustering features."""

    if full_data:
        X, _ = get_task_data("clustering", "all", config)
        X = X.sort_index()
    else:
        X = get_common_sample(config)

    preprocessor = build_preprocessor(
        "clustering",
        config,
        scale_numeric=True,
        dense_output=True
    )

    X_transformed = preprocessor.fit_transform(X)

    return X, X_transformed, preprocessor


def train_model(
    algorithm: str,
    config: dict,
    *,
    params: dict | None = None,
    full_data: bool = False
) -> dict:
    """Train a clustering model without supervised targets."""

    if full_data and algorithm != "kmeans":
        raise ValueError(
            "Full-data training is supported only for K-Means."
        )

    X, X_transformed, preprocessor = prepare_data(
        config,
        full_data=full_data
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