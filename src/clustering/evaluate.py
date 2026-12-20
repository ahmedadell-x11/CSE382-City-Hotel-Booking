"""Clustering evaluation and baseline result generation."""

import hashlib
from time import perf_counter

import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.evaluation.metrics import clustering_metrics
from src.tuning.experiment_logger import write_results
from src.clustering.train import prepare_data
from src.clustering.models import get_model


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


def run_baselines(config: dict) -> list[dict]:
    """Evaluate all three baseline clustering algorithms."""

    algorithms = [
        "kmeans",
        "gmm",
        "agglomerative"
    ]

    configuration = "baseline"
    sample_id = "common_sample"

    settings = config["task_settings"]["clustering"]

    # Prepare the common sample once for all algorithms.
    X, X_transformed, preprocessor = prepare_data(
        config,
        full_data=False,
        adjusted=True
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

    records = []
    all_assignments = []

    for algorithm in algorithms:

        print(f"\nTraining {algorithm} baseline...", flush=True)

        model = get_model(algorithm, config)

        # Measure model fitting time.
        start_time = perf_counter()

        model.fit(X_transformed)

        fit_seconds = perf_counter() - start_time

        # Extract cluster assignments.
        if hasattr(model, "labels_"):
            labels = model.labels_
        else:
            labels = model.predict(X_transformed)

        # Evaluate the clustering partition.
        metrics = evaluate_model(
            X_transformed,
            labels,
            algorithm,
            configuration=configuration,
            sample_id=sample_id
        )

        record = {
            "experiment_id":
                f"clustering:{algorithm}:baseline:"
                "original:cluster_sample:common_sample",

            "task": "clustering",
            "model": algorithm,
            "configuration": configuration,
            "representation": "original",
            "preprocessing": "schema_v1:adjusted:dense",
            "parameters": model.get_params(),
            "evaluation_split": "cluster_sample",
            "metrics": metrics,
            "training_time": fit_seconds,
            "split_hash": sample_hash,
            "seed": config["project"]["random_state"],
            "sample_id": sample_id
        }

        records.append(record)

        assignments = pd.DataFrame({
            "row_id": X.index.to_numpy(),
            "algorithm": algorithm,
            "configuration": configuration,
            "sample_id": sample_id,
            "label": labels
        })

        all_assignments.append(assignments)

        print("Silhouette Score:", metrics["silhouette"])
        print("Davies-Bouldin Index:", metrics["davies_bouldin"])
        print("Number of clusters:", metrics["n_clusters"])
        print("Cluster sizes:", metrics["cluster_sizes"])
        print("Training time:", fit_seconds, "seconds")

        if hasattr(model, "converged_"):
            print("Converged:", model.converged_)

        # Check for undersized clusters.
        for label, size in metrics["cluster_sizes"].items():

            fraction = size / len(labels)

            if fraction < settings["min_cluster_fraction"]:

                print(
                    f"Warning: Cluster {label} contains "
                    f"only {fraction:.2%} of the sample."
                )

    # Save all baseline results together.
    write_results("clustering", records, config)

    combined_assignments = pd.concat(
        all_assignments,
        ignore_index=True
    )

    combined_assignments.to_csv(
        output_dir / "cluster_assignments.csv",
        index=False,
        lineterminator="\n"
    )

    # Display baseline comparison.
    comparison = pd.DataFrame([
        {
            "Algorithm": record["model"],
            "Silhouette": record["metrics"]["silhouette"],
            "Davies-Bouldin": record["metrics"]["davies_bouldin"],
            "Clusters": record["metrics"]["n_clusters"],
            "Training time (s)": record["training_time"]
        }
        for record in records
    ])

    print("\nBaseline comparison:\n")

    print(comparison.round(6).to_string(index=False))

    print("\nSample SHA-256:", sample_hash)
    print("Total assignments:", len(combined_assignments))
    print("All baseline results saved successfully.")

    return records


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    run_baselines(config)