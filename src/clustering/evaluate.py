"""Clustering evaluation and baseline result generation."""

import hashlib

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.evaluation.metrics import clustering_metrics
from src.tuning.experiment_logger import write_results
from src.clustering.train import train_model, get_common_sample


def evaluate_model(
    X,
    labels,
    algorithm: str,
    *,
    configuration: str,
    sample_id: str
) -> dict:
    """Calculate internal clustering evaluation metrics."""

    return clustering_metrics(X, labels)


def run_baseline(config: dict) -> dict:
    """Train and evaluate the Milestone 1 K-Means baseline."""

    algorithm = "kmeans"
    configuration = "baseline"
    sample_id = "common_sample"

    result = train_model(algorithm, config)

    X = get_common_sample(config)

    if not np.array_equal(
        X.index.to_numpy(),
        result["row_ids"]
    ):
        raise ValueError("Sample row IDs do not match.")

    X_transformed = result["preprocessor"].transform(X)

    metrics = evaluate_model(
        X_transformed,
        result["labels"],
        algorithm,
        configuration=configuration,
        sample_id=sample_id
    )

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    sample_path = output_dir / "sample_indices.csv"

    sample_hash = hashlib.sha256(
        sample_path.read_bytes()
    ).hexdigest()

    record = {
        "experiment_id":
            "clustering:kmeans:baseline:original:"
            "cluster_sample:common_sample",

        "task": "clustering",
        "model": algorithm,
        "configuration": configuration,
        "representation": "original",
        "preprocessing": "schema_v1:scaled:dense",
        "parameters": result["model"].get_params(),
        "evaluation_split": result["scope"],
        "metrics": metrics,
        "training_time": result["fit_seconds"],
        "split_hash": sample_hash,
        "seed": config["project"]["random_state"],
        "sample_id": sample_id
    }

    write_results("clustering", [record], config)

    assignments = pd.DataFrame({
        "row_id": result["row_ids"],
        "algorithm": algorithm,
        "configuration": configuration,
        "sample_id": sample_id,
        "label": result["labels"]
    })

    assignments.to_csv(
        output_dir / "cluster_assignments.csv",
        index=False,
        lineterminator="\n"
    )

    print("K-Means baseline evaluation")
    print("Silhouette Score:", metrics["silhouette"])
    print("Davies-Bouldin Index:", metrics["davies_bouldin"])
    print("Number of clusters:", metrics["n_clusters"])
    print("Cluster sizes:", metrics["cluster_sizes"])
    print("Training time:", result["fit_seconds"])
    print("Sample SHA-256:", sample_hash)

    minimum_fraction = config["task_settings"][
        "clustering"
    ]["min_cluster_fraction"]

    for label, size in metrics["cluster_sizes"].items():
        fraction = size / len(result["labels"])

        if fraction < minimum_fraction:
            print(
                f"Warning: Cluster {label} contains "
                f"only {fraction:.2%} of the sample."
            )

    return record


if __name__ == "__main__":
    config = load_config_for_tasks(["clustering"])
    run_baseline(config)