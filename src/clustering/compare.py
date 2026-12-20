"""Compare baseline and optimized clustering configurations."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.train import prepare_data
from src.clustering.models import get_model
from src.clustering.selection import select_candidate, selection_record
from src.clustering.evaluate import evaluate_model
from src.tuning.experiment_logger import write_results


def run_comparison(config: dict) -> pd.DataFrame:
    """Compare all baseline and selected configurations."""

    settings = config["task_settings"]["clustering"]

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

    searches = {
        record["model"]: record
        for record in search_results
    }

    # Use the same fitted preprocessing for every model.
    X, X_transformed, preprocessor = prepare_data(
        config,
        full_data=False,
        adjusted=True
    )

    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    for search in search_results:
        if search["split_hash"] != sample_hash:
            raise ValueError("Comparison sample hash mismatch.")

    records = []
    assignments = []
    summary = []

    algorithms = [
        "kmeans",
        "gmm",
        "agglomerative"
    ]

    for algorithm in algorithms:

        for configuration in ["baseline", "tuned"]:

            print(
                f"\nTraining {algorithm} - {configuration}",
                flush=True
            )

            model = get_model(algorithm, config)

            selected = None

            if configuration == "tuned":

                search = searches[algorithm]

                selected = select_candidate(search)
                model.set_params(**selected["params"])

            start_time = perf_counter()

            model.fit(X_transformed)

            fit_seconds = perf_counter() - start_time

            if hasattr(model, "labels_"):
                labels = model.labels_
            else:
                labels = model.predict(X_transformed)

            metrics = evaluate_model(
                X_transformed,
                labels,
                algorithm,
                configuration=configuration,
                sample_id="common_sample"
            )

            smallest_cluster = min(
                metrics["cluster_sizes"].values()
            )

            minimum_fraction = (
                smallest_cluster / len(labels)
            )

            accepted = (
                metrics["n_clusters"] >= 2
                and metrics["n_clusters"] < len(labels)
                and minimum_fraction >= settings["min_cluster_fraction"]
                and np.isfinite(metrics["silhouette"])
                and np.isfinite(metrics["davies_bouldin"])
                and getattr(model, "converged_", True)
            )

            # Verify that selected configurations reproduce
            # their original optimization results.
            if selected is not None:

                if not accepted:
                    raise ValueError(
                        f"Selected {algorithm} model is invalid."
                    )

                for metric in ["silhouette", "davies_bouldin"]:

                    if not np.isclose(
                        metrics[metric],
                        selected["metrics"][metric]
                    ):
                        raise ValueError(
                            f"{algorithm}: {metric} mismatch."
                        )

                if (
                    metrics["cluster_sizes"]
                    != selected["metrics"]["cluster_sizes"]
                ):
                    raise ValueError(
                        f"{algorithm}: cluster sizes mismatch."
                    )

            record = {
                "experiment_id":
                    f"clustering:{algorithm}:{configuration}:"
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
                "sample_id": "common_sample"
            }

            model_assignments = pd.DataFrame({
                "row_id": X.index.to_numpy(),
                "algorithm": algorithm,
                "configuration": configuration,
                "sample_id": "common_sample",
                "label": labels
            })

            records.append(record)
            assignments.append(model_assignments)

            status = "accepted" if accepted else "rejected"

            summary.append({
                "algorithm": algorithm,
                "configuration": configuration,
                "silhouette": metrics["silhouette"],
                "davies_bouldin": metrics["davies_bouldin"],
                "n_clusters": metrics["n_clusters"],
                "smallest_cluster": smallest_cluster,
                "min_cluster_fraction": minimum_fraction,
                "training_time": fit_seconds,
                "status": status,
                "parameters": json.dumps(
                    model.get_params(),
                    sort_keys=True
                ),
                "cluster_sizes": json.dumps(
                    metrics["cluster_sizes"],
                    sort_keys=True
                ),
                "split_hash": sample_hash
            })

            print("Silhouette:", metrics["silhouette"])
            print("Davies-Bouldin:", metrics["davies_bouldin"])
            print("Cluster sizes:", metrics["cluster_sizes"])
            print("Training time:", fit_seconds)
            print("Status:", status)

    # Save official experiment records.
    write_results("clustering", records, config)

    pd.concat(
        assignments,
        ignore_index=True
    ).to_csv(
        output_dir / "cluster_assignments.csv",
        index=False,
        lineterminator="\n"
    )

    # Save the six official configurations.
    comparison = pd.DataFrame(summary)

    comparison.to_csv(
        output_dir / "comparison_summary.csv",
        index=False,
        lineterminator="\n"
    )

    selection = {
        "preprocessing": "schema_v1:adjusted:dense",
        "sample_hash": sample_hash,
        "search_results_canonical_sha256": hashlib.sha256(
            json.dumps(
                search_results,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False
            ).encode("utf-8")
        ).hexdigest(),
        "selections": [
            selection_record(search)
            for search in search_results
        ]
    }

    (output_dir / "model_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8"
    )

    print("\nClustering comparison:\n")

    print(
        comparison[
            [
                "algorithm",
                "configuration",
                "silhouette",
                "davies_bouldin",
                "n_clusters",
                "smallest_cluster",
                "training_time",
                "status"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nComparison saved successfully.")

    return comparison


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    run_comparison(config)