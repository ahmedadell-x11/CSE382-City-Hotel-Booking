"""Supplementary hierarchical clustering experiments."""

import hashlib
import json
from copy import deepcopy

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.optimize import optimize_model


def run_exploration(config: dict) -> dict:
    """Investigate cosine distance without changing the official search."""

    config = deepcopy(config)

    settings = config["task_settings"]["clustering"]

    settings["search_spaces"]["agglomerative"]["linkage"] = [
        "average",
        "complete"
    ]

    settings["search_spaces"]["agglomerative"]["metric"] = [
        "cosine"
    ]

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    original_results = json.loads(
        (output_dir / "original_methodology" / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    result = optimize_model("agglomerative", config)

    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    if not all(
        record["split_hash"] == sample_hash
        for record in original_results
    ):
        raise ValueError(
            "Exploratory sample differs from the original sample."
        )

    record = {
        "task": "clustering",
        "model": "agglomerative",
        "representation": "original",
        "method": "systematic",
        "experiment_type": "supplementary_cosine_search",
        "search_space": result["search_space"],
        "optimization_metric": "silhouette",
        "best_params": result["best_params"],
        "best_cv_score": result["best_score"],
        "split_hash": sample_hash,
        "min_cluster_fraction": settings["min_cluster_fraction"],
        "fit_seconds": sum(
            candidate["fit_seconds"] or 0
            for candidate in result["candidates"]
        ),
        "candidates": result["candidates"]
    }

    output_path = (
        output_dir / "hierarchical_cosine_search.json"
    )

    output_path.write_text(
        json.dumps(
            record,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    valid_candidates = [
        candidate
        for candidate in result["candidates"]
        if candidate["status"] == "ok"
    ]

    print("\nSupplementary search summary:")
    print("Total candidates:", len(result["candidates"]))
    print("Accepted candidates:", len(valid_candidates))
    print("Best parameters:", result["best_params"])
    print("Best Silhouette:", result["best_score"])

    if valid_candidates:

        best_candidate = next(
            candidate
            for candidate in valid_candidates
            if candidate["params"] == result["best_params"]
        )

        print("Best configuration metrics:")
        print(best_candidate["metrics"])

    print("Sample SHA-256:", sample_hash)
    print("Results saved to:", output_path)

    return record


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    run_exploration(config)