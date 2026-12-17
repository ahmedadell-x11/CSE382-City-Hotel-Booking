"""Supplementary three-algorithm adjusted preprocessing comparison."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.clustering.explore_preprocessing import (
    load_experiment_sample,
    alternative_representation,
)
from src.clustering.models import get_model
from src.clustering.optimize import _search_algorithm
from src.evaluation.metrics import clustering_metrics
from src.preprocessing.pipelines import build_preprocessor
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


ALGORITHMS = ("kmeans", "gmm", "agglomerative")


def evaluate_configuration(
    algorithm, configuration, params,
    config, sample, original, adjusted
):
    model = get_model(algorithm, config)

    if params:
        model.set_params(**params)

    start = perf_counter()

    model.fit(adjusted)

    elapsed = perf_counter() - start

    if hasattr(model, "labels_"):
        labels = model.labels_
    else:
        labels = model.predict(adjusted)

    a = clustering_metrics(adjusted, labels)
    o = clustering_metrics(original, labels)

    sizes = a["cluster_sizes"]
    smallest = min(sizes.values())
    fraction = smallest / len(sample)

    accepted = (
        2 <= a["n_clusters"] < len(sample)
        and fraction >= config["task_settings"]["clustering"]["min_cluster_fraction"]
        and getattr(model, "converged_", True)
        and all(
            v is not None and np.isfinite(v)
            for v in (a["silhouette"], a["davies_bouldin"])
        )
    )

    record = {
        "algorithm": algorithm,
        "configuration": configuration,
        "parameters": json.dumps(model.get_params(), sort_keys=True),
        "adjusted_silhouette": a["silhouette"],
        "adjusted_davies_bouldin": a["davies_bouldin"],
        "original_space_silhouette": o["silhouette"],
        "original_space_davies_bouldin": o["davies_bouldin"],
        "n_clusters": a["n_clusters"],
        "cluster_sizes": json.dumps(sizes, sort_keys=True),
        "smallest_cluster": smallest,
        "min_cluster_fraction": fraction,
        "training_time": elapsed,
        "status": "accepted" if accepted else "rejected",
        "methodology": "supplementary_adjusted_preprocessing"
    }

    return record, labels


def run(config, output_dir):

    output_dir = Path(output_dir).resolve()

    official = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    ).resolve()

    artifacts = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
    ).resolve()

    if (
        output_dir == official
        or (
            official in output_dir.parents
            and output_dir != official / "exploratory_comparison"
        )
        or output_dir == artifacts
        or artifacts in output_dir.parents
    ):
        raise ValueError("Use a separate supplementary directory.")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Choose an empty output directory.")

    settings = config["task_settings"]["clustering"]

    sample, sample_hash = load_experiment_sample(config)

    original_searches = json.loads(
        (official / "original_methodology" / "search_results.json").read_text(
            encoding="utf-8"
        )
    )

    for search in original_searches:

        if (
            search["search_space"]
            != settings["search_spaces"][search["model"]]
        ):
            raise ValueError("Original search grid mismatch.")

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

    assert original.shape == adjusted.shape
    assert np.isfinite(adjusted).all()

    searches = []
    summary = []
    assignments = []
    numerical_profiles = []
    categorical_profiles = []

    for algorithm in ALGORITHMS:

        result = _search_algorithm(
            algorithm,
            config,
            adjusted
        )

        searches.append({
            "algorithm": algorithm,
            "sample_hash": sample_hash,
            "representation": "supplementary_adjusted",
            **result
        })

        configurations = [
            ("baseline", None)
        ]

        if result["best_params"]:

            configurations.append(
                ("tuned_by_silhouette", result["best_params"])
            )

        if algorithm == "agglomerative":

            configurations.append((
                "stability_supported",
                {
                    "linkage": "ward",
                    "metric": "euclidean",
                    "n_clusters": 2
                }
            ))

        for name, params in configurations:

            record, labels = evaluate_configuration(
                algorithm,
                name,
                params,
                config,
                sample,
                original,
                adjusted
            )

            if name == "tuned_by_silhouette":

                selected = next(
                    c for c in result["candidates"]
                    if c["params"] == params
                    and c["status"] == "ok"
                )

                assert record["status"] == "accepted"

                for metric in ("silhouette", "davies_bouldin"):

                    if not np.isclose(
                        record["adjusted_" + metric],
                        selected["metrics"][metric]
                    ):
                        raise ValueError("Tuned metric mismatch.")

                if (
                    json.loads(record["cluster_sizes"])
                    != selected["metrics"]["cluster_sizes"]
                ):
                    raise ValueError("Tuned cluster-size mismatch.")

            summary.append(record)

            assignments.append(pd.DataFrame({
                "algorithm": algorithm,
                "configuration": name,
                "row_id": sample.index,
                "label": labels
            }))

            raw = sample.assign(
                cluster=labels,
                total_nights=(
                    sample["StaysInWeekNights"]
                    + sample["StaysInWeekendNights"]
                )
            )

            for cluster, group in raw.groupby("cluster"):

                meta = {
                    "algorithm": algorithm,
                    "configuration": name,
                    "cluster": int(cluster),
                    "n_bookings": len(group),
                    "fraction": len(group) / len(sample)
                }

                profile = dict(meta)

                for feature in [
                    *settings["numeric_features"],
                    "total_nights"
                ]:

                    profile[feature + "_mean"] = group[feature].mean()
                    profile[feature + "_median"] = group[feature].median()

                numerical_profiles.append(profile)

                for feature in settings["categorical_features"]:

                    proportions = (
                        group[feature]
                        .fillna("__MISSING__")
                        .value_counts(normalize=True)
                    )

                    for category, fraction in proportions.items():

                        categorical_profiles.append({
                            **meta,
                            "feature": feature,
                            "category": category,
                            "category_fraction": fraction
                        })

    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "adjusted_search_results.json").write_text(
        json.dumps(searches, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    comparison = pd.DataFrame(summary)

    files = {
        "adjusted_comparison.csv": comparison,
        "adjusted_assignments.csv": pd.concat(
            assignments, ignore_index=True
        ),
        "numerical_profiles.csv": pd.DataFrame(numerical_profiles),
        "categorical_profiles.csv": pd.DataFrame(categorical_profiles)
    }

    for filename, data in files.items():

        data.to_csv(
            output_dir / filename,
            index=False,
            lineterminator="\n"
        )

    (output_dir / "sample_hash.txt").write_text(
        sample_hash,
        encoding="utf-8"
    )

    print("\nADJUSTED SEARCH SUMMARY")

    for search in searches:

        candidates = search["candidates"]

        print(
            search["algorithm"],
            "| Total:", len(candidates),
            "| Accepted:", sum(
                c["status"] == "ok"
                for c in candidates
            ),
            "| Best parameters:", search["best_params"],
            "| Best Silhouette:", search["best_score"]
        )

    print("\nADJUSTED THREE-ALGORITHM COMPARISON")

    columns = [
        "algorithm",
        "configuration",
        "adjusted_silhouette",
        "adjusted_davies_bouldin",
        "original_space_silhouette",
        "original_space_davies_bouldin",
        "cluster_sizes",
        "status"
    ]

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nNUMERICAL CLUSTER PROFILES")

    print(
        pd.DataFrame(numerical_profiles)
        .round(3)
        .to_string(index=False)
    )

    print("\nSaved supplementary results:", output_dir)

    return comparison


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path
    )

    args = parser.parse_args()

    run(
        load_config_for_tasks(["clustering"]),
        args.output_dir
    )
