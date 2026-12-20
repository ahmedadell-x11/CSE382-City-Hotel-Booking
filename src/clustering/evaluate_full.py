"""Evaluate the optimized full-data K-Means pipeline."""

import csv
import hashlib
import json

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.train import fit_full_kmeans
from src.clustering.evaluate import evaluate_model
from src.clustering.interpretation import create_profiles
from src.data.splits import get_task_data
from src.tuning.experiment_logger import write_results


def evaluate_full_kmeans(config: dict) -> dict:
    """Record full-data K-Means results separately."""

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    sample_path = output_dir / "sample_indices.csv"

    sample_hash = hashlib.sha256(
        sample_path.read_bytes()
    ).hexdigest()

    # Preserve all existing common-sample results.
    records = []

    with (output_dir / "results.csv").open(
        encoding="utf-8",
        newline=""
    ) as file:

        for record in csv.DictReader(file):

            if record["evaluation_split"] == "cluster_full":
                continue

            record["parameters"] = json.loads(
                record["parameters"]
            )

            record["metrics"] = json.loads(
                record["metrics"]
            )

            record["training_time"] = float(
                record["training_time"]
            )

            record["seed"] = int(record["seed"])

            if record["split_hash"] != sample_hash:
                raise ValueError("Sample hash mismatch.")

            records.append(record)

    if len(records) != 6:
        raise ValueError("Expected six common-sample results.")

    if any(
        record["preprocessing"] != "schema_v1:adjusted:dense"
        for record in records
    ):
        raise ValueError("Common-sample preprocessing mismatch.")

    # Train on all eligible bookings.
    result = fit_full_kmeans(config)

    model = result["model"]
    preprocessor = result["preprocessor"]

    full_labels = result["labels"]
    full_row_ids = result["row_ids"]

    if hashlib.sha256(
        sample_path.read_bytes()
    ).hexdigest() != sample_hash:
        raise ValueError("Common sample changed.")

    # Retrieve the same fixed evaluation rows.
    sample_indices = pd.read_csv(sample_path)

    X, _ = get_task_data(
        "clustering",
        "all",
        config
    )

    sample = X.loc[
        sample_indices["row_id"].tolist()
    ]

    # Use the full-data fitted preprocessor.
    X_sample_transformed = preprocessor.transform(
        sample
    )

    sample_labels = model.predict(
        X_sample_transformed
    )

    metrics = evaluate_model(
        X_sample_transformed,
        sample_labels,
        "kmeans",
        configuration="tuned",
        sample_id="full_data"
    )

    # Calculate actual cluster sizes across all bookings.
    labels, counts = np.unique(
        full_labels,
        return_counts=True
    )

    full_cluster_sizes = {
        str(label): int(count)
        for label, count in zip(labels, counts)
    }

    # Keep this experiment separate from common-sample fits.
    record = {
        "experiment_id":
            "clustering:kmeans:tuned:original:"
            "cluster_full:full_data",
        "task": "clustering",
        "model": "kmeans",
        "configuration": "tuned",
        "representation": "original",
        "preprocessing": "schema_v1:adjusted:dense",
        "parameters": model.get_params(),
        "evaluation_split": "cluster_full",
        "metrics": metrics,
        "training_time": result["fit_seconds"],
        "split_hash": sample_hash,
        "seed": config["project"]["random_state"],
        "sample_id": "full_data"
    }

    records.append(record)

    write_results(
        "clustering",
        records,
        config
    )

    # Save full-data cluster assignments.
    assignments = pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )

    assignments = assignments[
        assignments["sample_id"] != "full_data"
    ]

    full_assignments = pd.DataFrame({
        "row_id": full_row_ids,
        "algorithm": "kmeans",
        "configuration": "tuned",
        "sample_id": "full_data",
        "label": full_labels
    })

    pd.concat(
        [assignments, full_assignments],
        ignore_index=True
    ).to_csv(
        output_dir / "cluster_assignments.csv",
        index=False,
        lineterminator="\n"
    )

    # Document the distinction between fit and evaluation.
    summary = {
        "algorithm": "kmeans",
        "configuration": "tuned",
        "preprocessing": "schema_v1:adjusted:dense",
        "training_scope": "full_data",
        "evaluation_scope": "fixed_common_sample",
        "training_rows": len(full_labels),
        "evaluation_rows": len(sample),
        "full_cluster_sizes": full_cluster_sizes,
        "sample_metrics": metrics,
        "training_time": result["fit_seconds"],
        "parameters": model.get_params(),
        "split_hash": sample_hash
    }

    (output_dir / "full_kmeans_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # Update profiles to include full-data assignments.
    create_profiles(config)

    print("\nFull-data K-Means evaluation:")

    print("Training rows:", len(full_labels))
    print("Evaluation rows:", len(sample))
    print("Full cluster sizes:", full_cluster_sizes)
    print("Sample cluster sizes:", metrics["cluster_sizes"])
    print("Silhouette:", metrics["silhouette"])
    print("Davies-Bouldin:", metrics["davies_bouldin"])
    print("Training time:", result["fit_seconds"])

    print("\nFull-data evaluation saved successfully.")

    return summary


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    evaluate_full_kmeans(config)