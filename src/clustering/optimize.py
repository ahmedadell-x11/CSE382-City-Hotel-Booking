"""Systematic hyperparameter optimization for clustering."""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterGrid

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.models import get_model
from src.clustering.train import prepare_data
from src.clustering.evaluate import evaluate_model
from src.tuning.experiment_logger import write_search_results


def _search_algorithm(algorithm, config, X_transformed):
    """Evaluate every compatible parameter combination."""

    settings = config["task_settings"]["clustering"]

    search_space = settings["search_spaces"][algorithm]

    combinations = list(ParameterGrid(search_space))

    minimum_fraction = settings["min_cluster_fraction"]

    candidates = []
    valid_candidates = []

    print(
        f"\nOptimizing {algorithm}: "
        f"{len(combinations)} parameter combinations",
        flush=True
    )

    for index, params in enumerate(combinations, start=1):

        candidate = {
            "params": params,
            "mean_score": None,
            "std_score": None,
            "fold_scores": [],
            "fit_seconds": None,
            "status": "failed",
            "reason": None,
            "sample_id": "common_sample",
            "metrics": {
                "silhouette": None,
                "davies_bouldin": None,
                "n_clusters": 0,
                "cluster_sizes": {}
            }
        }

        print(
            f"[{index}/{len(combinations)}] {params}",
            flush=True
        )

        # Ward linkage requires Euclidean distance.
        if (
            algorithm == "agglomerative"
            and params["linkage"] == "ward"
            and params["metric"] != "euclidean"
        ):
            candidate["reason"] = (
                "Ward linkage requires Euclidean distance."
            )

            candidates.append(candidate)

            print("Incompatible combination.", flush=True)

            continue

        try:

            model = get_model(algorithm, config)

            model.set_params(**params)

            start_time = perf_counter()

            try:
                model.fit(X_transformed)
            finally:
                candidate["fit_seconds"] = (
                    perf_counter() - start_time
                )

            if hasattr(model, "labels_"):
                labels = model.labels_
            else:
                labels = model.predict(X_transformed)

            metrics = evaluate_model(
                X_transformed,
                labels,
                algorithm,
                configuration="tuned",
                sample_id="common_sample"
            )

            candidate["metrics"] = metrics

            cluster_sizes = metrics["cluster_sizes"]

            # Validate the clustering partition.
            if metrics["n_clusters"] < 2:

                candidate["reason"] = (
                    "Fewer than two clusters."
                )

            elif metrics["n_clusters"] >= len(labels):

                candidate["reason"] = (
                    "Singleton-only partition."
                )

            elif any(
                size / len(labels) < minimum_fraction
                for size in cluster_sizes.values()
            ):

                candidate["reason"] = (
                    "At least one cluster is smaller "
                    "than the minimum cluster fraction."
                )

            elif (
                hasattr(model, "converged_")
                and not model.converged_
            ):

                candidate["reason"] = (
                    "Model failed to converge."
                )

            elif (
                metrics["silhouette"] is None
                or metrics["davies_bouldin"] is None
                or not np.isfinite(metrics["silhouette"])
                or not np.isfinite(metrics["davies_bouldin"])
            ):

                candidate["reason"] = (
                    "Undefined or nonfinite evaluation metrics."
                )

            else:

                candidate["status"] = "ok"
                candidate["reason"] = None

                candidate["mean_score"] = metrics["silhouette"]

                valid_candidates.append(candidate)

            print(
                "Silhouette:",
                metrics["silhouette"],
                "| Davies-Bouldin:",
                metrics["davies_bouldin"],
                "| Status:",
                candidate["status"],
                flush=True
            )

            if candidate["reason"]:

                print(
                    "Reason:",
                    candidate["reason"],
                    flush=True
                )

        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError
        ) as error:

            candidate["reason"] = str(error)

            print("Failed:", error, flush=True)

        candidates.append(candidate)

    # Select the best valid configuration.
    if valid_candidates:

        best_candidate = min(
            valid_candidates,
            key=lambda item: (
                -item["metrics"]["silhouette"],
                item["metrics"]["davies_bouldin"],
                json.dumps(item["params"], sort_keys=True)
            )
        )

        best_params = best_candidate["params"]

        best_score = best_candidate["mean_score"]

    else:

        best_params = {}
        best_score = None

    print(f"\nBest parameters for {algorithm}: {best_params}")

    print("Best Silhouette Score:", best_score)

    print(
        "Valid configurations:",
        len(valid_candidates),
        "/",
        len(combinations)
    )

    return {
        "best_params": best_params,
        "best_score": best_score,
        "search_space": search_space,
        "optimization_metric": "silhouette",
        "candidates": candidates
    }


def optimize_model(algorithm: str, config: dict) -> dict:
    """Optimize one clustering algorithm."""

    _, X_transformed, _ = prepare_data(
        config,
        full_data=False
    )

    return _search_algorithm(
        algorithm,
        config,
        X_transformed
    )


def run_optimization(config: dict) -> list[dict]:
    """Run and save all three optimization searches."""

    algorithms = [
        "kmeans",
        "gmm",
        "agglomerative"
    ]

    # Use one fitted adjusted preprocessor and one common sample.
    _, X_transformed, _ = prepare_data(
        config,
        full_data=False,
        adjusted=True
    )

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    # Verify that optimization uses the baseline sample.
    baselines = pd.read_csv(
        output_dir / "results.csv"
    )

    baseline_hashes = baselines.loc[
        baselines["configuration"] == "baseline",
        "split_hash"
    ]

    if (
        len(baseline_hashes) != 3
        or not baseline_hashes.eq(sample_hash).all()
    ):

        raise ValueError(
            "Optimization sample differs from baseline sample."
        )

    baseline_preprocessing = baselines.loc[
        baselines["configuration"] == "baseline",
        "preprocessing"
    ]

    if not baseline_preprocessing.eq(
        "schema_v1:adjusted:dense"
    ).all():
        raise ValueError(
            "Optimization requires adjusted preprocessing baselines."
        )

    records = []

    for algorithm in algorithms:

        result = _search_algorithm(
            algorithm,
            config,
            X_transformed
        )

        total_fit_seconds = sum(
            candidate["fit_seconds"] or 0
            for candidate in result["candidates"]
        )

        record = {
            "task": "clustering",
            "model": algorithm,
            "representation": "original",
            "method": "systematic",
            "search_space": result["search_space"],
            "optimization_metric": "silhouette",
            "best_params": result["best_params"],
            "best_cv_score": result["best_score"],
            "fit_seconds": total_fit_seconds,
            "split_hash": sample_hash,
            "candidates": result["candidates"]
        }

        records.append(record)

        # Save completed searches after each algorithm.
        write_search_results(
            "clustering",
            records,
            config
        )

    print("\nOptimization summary:")

    for record in records:

        print("\nAlgorithm:", record["model"])

        print("Best parameters:", record["best_params"])

        print("Best Silhouette:", record["best_cv_score"])

        print("Total fitting time:", record["fit_seconds"])

    print("\nAll optimization results saved successfully.")

    return records


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    run_optimization(config)