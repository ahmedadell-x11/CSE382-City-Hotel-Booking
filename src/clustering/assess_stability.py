"""Supplementary clustering stability investigation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.clustering.explore_preprocessing import (
    alternative_representation,
    load_experiment_sample,
)
from src.clustering.models import get_model
from src.data.splits import get_task_data
from src.evaluation.metrics import clustering_metrics
from src.preprocessing.pipelines import build_preprocessor
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


CANDIDATES = {
    "adjusted_complete_manhattan": (
        "adjusted", "complete", "manhattan", 2
    ),
    "adjusted_ward_euclidean": (
        "adjusted", "ward", "euclidean", 2
    ),
    "original_complete_cosine": (
        "original", "complete", "cosine", 3
    ),
}

SEEDS = (43, 44, 45, 46, 47)


def compare_partitions(reference, current):

    shared = pd.concat(
        [
            reference.rename("reference"),
            current.rename("current"),
        ],
        axis=1,
        join="inner"
    )

    if len(shared) < 2:
        raise ValueError("Insufficient overlapping bookings.")

    counts = pd.crosstab(
        shared.reference,
        shared.current
    ).reindex(
        index=sorted(reference.unique()),
        columns=sorted(current.unique()),
        fill_value=0
    )

    a = counts.to_numpy()

    union = (
        a.sum(axis=1)[:, None]
        + a.sum(axis=0)[None, :]
        - a
    )

    jaccard = np.divide(
        a,
        union,
        out=np.zeros_like(a, dtype=float),
        where=union > 0
    )

    i, j = linear_sum_assignment(-jaccard)

    matches = []

    for r, c in zip(i, j):

        matches.append({
            "reference_cluster": int(counts.index[r]),
            "current_cluster": int(counts.columns[c]),
            "reference_overlap_count": int(a[r].sum()),
            "current_overlap_count": int(a[:, c].sum()),
            "intersection_count": int(a[r, c]),
            "jaccard": (
                float(jaccard[r, c])
                if union[r, c] else None
            )
        })

    ari = None

    if (
        shared.reference.nunique() >= 2
        and shared.current.nunique() >= 2
    ):

        ari = float(
            adjusted_rand_score(
                shared.reference,
                shared.current
            )
        )

    return len(shared), ari, matches


def verify_reference(labels, path):

    saved = pd.read_csv(path).set_index("row_id")["label"]

    if (
        not saved.index.is_unique
        or set(saved.index) != set(labels.index)
    ):

        raise ValueError(f"Reference row IDs differ: {path}")

    ari = adjusted_rand_score(
        saved.loc[labels.index],
        labels
    )

    if not np.isclose(ari, 1.0):

        raise ValueError(f"Reference partition differs: {path}")


def run(config, output_dir):

    settings = config["task_settings"]["clustering"]

    official = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    ).resolve()

    artifacts = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
    ).resolve()

    output_dir = Path(output_dir).resolve()

    if (
        output_dir == official
        or (
            official in output_dir.parents
            and output_dir != official / "exploratory_stability"
        )
    ):

        raise ValueError("Use a separate stability directory.")

    if output_dir == artifacts or artifacts in output_dir.parents:

        raise ValueError("Do not write diagnostics into artifacts.")

    if output_dir.exists() and any(output_dir.iterdir()):

        raise FileExistsError("Choose an empty output directory.")

    reference, sample_hash = load_experiment_sample(config)

    X, y = get_task_data("clustering", "all", config)

    if y is not None:

        raise ValueError("Unexpected supervised target.")

    X = X.sort_index()

    size = settings["comparison_sample_size"]
    minimum = settings["min_cluster_fraction"]
    numeric = settings["numeric_features"]
    ref_seed = config["project"]["random_state"]

    samples = [
        ("reference", ref_seed, reference)
    ]

    for seed in SEEDS:

        samples.append((
            "independent",
            seed,
            X.sample(
                n=size,
                random_state=seed
            ).sort_index()
        ))

        samples.append((
            "reference_subsample",
            seed,
            reference.sample(
                n=int(0.8 * size),
                random_state=seed
            ).sort_index()
        ))

    rows = []
    profiles = []
    matches = []
    categorical = []
    sample_rows = []

    reference_labels = {}

    for kind, seed, sample in samples:

        sample_id = f"{kind}_{seed}"

        row_hash = hashlib.sha256(
            ("\n".join(map(str, sample.index)) + "\n").encode()
        ).hexdigest()

        sample_rows.append({
            "sample_id": sample_id,
            "sample_type": kind,
            "seed": seed,
            "n_bookings": len(sample),
            "row_id_sha256": row_hash
        })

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
            numeric
        )

        for name, (rep, linkage, metric, k) in CANDIDATES.items():

            features = adjusted if rep == "adjusted" else original

            model = get_model(
                "agglomerative",
                config
            ).set_params(
                linkage=linkage,
                metric=metric,
                n_clusters=k
            )

            labels = pd.Series(
                model.fit_predict(features),
                index=sample.index,
                name="label"
            )

            euclidean = clustering_metrics(features, labels)

            original_metrics = clustering_metrics(
                original,
                labels
            )

            sizes = euclidean["cluster_sizes"]

            native = (
                euclidean["silhouette"]
                if metric == "euclidean"
                else float(
                    silhouette_score(
                        features,
                        labels,
                        metric=metric
                    )
                )
            )

            if kind == "reference":

                reference_labels[name] = labels

                if name == "adjusted_complete_manhattan":

                    verify_reference(
                        labels,
                        official
                        / "exploratory_preprocessing"
                        / "best_exploratory_assignments.csv"
                    )

                elif name == "original_complete_cosine":

                    verify_reference(
                        labels,
                        official / "original_methodology" / "hierarchical_cosine_assignments.csv"
                    )

            shared, ari, matching = compare_partitions(
                reference_labels[name],
                labels
            )

            accepted = (
                min(sizes.values()) / len(labels) >= minimum
                and euclidean["n_clusters"] >= 2
                and all(
                    v is not None and np.isfinite(v)
                    for v in (
                        euclidean["silhouette"],
                        euclidean["davies_bouldin"]
                    )
                )
            )

            rows.append({
                "candidate": name,
                "sample_id": sample_id,
                "sample_type": kind,
                "seed": seed,
                "n_bookings": len(sample),
                "transformed_features": features.shape[1],
                "fit_metric": metric,
                "n_clusters": k,
                "cluster_sizes": json.dumps(sizes, sort_keys=True),
                "min_cluster_fraction": min(sizes.values()) / len(labels),
                "accepted": accepted,
                "euclidean_silhouette": euclidean["silhouette"],
                "davies_bouldin": euclidean["davies_bouldin"],
                "original_space_euclidean_silhouette": original_metrics["silhouette"],
                "original_space_davies_bouldin": original_metrics["davies_bouldin"],
                "fit_metric_silhouette": native,
                "overlap_count": shared,
                "ari_to_reference": ari
            })

            match_map = {
                m["current_cluster"]: m["reference_cluster"]
                for m in matching
            }

            for m in matching:

                matches.append({
                    "candidate": name,
                    "sample_id": sample_id,
                    "sample_type": kind,
                    "seed": seed,
                    **m
                })

            raw = sample.assign(
                cluster=labels,
                total_nights=(
                    sample["StaysInWeekendNights"]
                    + sample["StaysInWeekNights"]
                )
            )

            for label, group in raw.groupby("cluster"):

                meta = {
                    "candidate": name,
                    "sample_id": sample_id,
                    "sample_type": kind,
                    "seed": seed,
                    "cluster": int(label),
                    "matched_reference_cluster": match_map.get(int(label)),
                    "n_bookings": len(group),
                    "fraction": len(group) / len(sample)
                }

                profile = dict(meta)

                for feature in [*numeric, "total_nights"]:

                    profile[f"{feature}_mean"] = group[feature].mean()
                    profile[f"{feature}_median"] = group[feature].median()

                profile["total_nights_p25"] = group.total_nights.quantile(0.25)
                profile["total_nights_p75"] = group.total_nights.quantile(0.75)

                profiles.append(profile)

                for feature in settings["categorical_features"]:

                    proportions = (
                        group[feature]
                        .fillna("__MISSING__")
                        .value_counts(normalize=True)
                    )

                    for category, fraction in proportions.items():

                        categorical.append({
                            **meta,
                            "feature": feature,
                            "category": category,
                            "category_fraction": fraction
                        })

            print(
                name,
                sample_id,
                "sizes =", sizes,
                "Euclidean =", round(euclidean["silhouette"], 4),
                "Native =", round(native, 4),
                "ARI =", None if ari is None else round(ari, 4),
                "Shared =", shared,
                "Accepted =", accepted,
                flush=True
            )

    results = pd.DataFrame(rows)

    summary = (
        results[results.sample_type != "reference"]
        .groupby(["candidate", "sample_type"])
        .agg(
            runs=("accepted", "size"),
            accepted_runs=("accepted", "sum"),
            min_cluster_fraction_min=("min_cluster_fraction", "min"),
            euclidean_silhouette_mean=("euclidean_silhouette", "mean"),
            euclidean_silhouette_std=("euclidean_silhouette", "std"),
            ari_mean=("ari_to_reference", "mean"),
            ari_min=("ari_to_reference", "min"),
            ari_defined_runs=("ari_to_reference", "count"),
            overlap_min=("overlap_count", "min")
        )
        .reset_index()
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "stability_runs.csv": results,
        "stability_summary.csv": summary,
        "cluster_profiles.csv": pd.DataFrame(profiles),
        "categorical_profiles.csv": pd.DataFrame(categorical),
        "overlap_matches.csv": pd.DataFrame(matches),
        "sample_manifest.csv": pd.DataFrame(sample_rows)
    }

    for filename, data in files.items():

        data.to_csv(
            output_dir / filename,
            index=False,
            lineterminator="\n"
        )

    (output_dir / "reference_sample_hash.txt").write_text(
        sample_hash,
        encoding="utf-8"
    )

    print("\nREFERENCE METRICS")

    print(
        results[results.sample_type == "reference"][
            [
                "candidate",
                "euclidean_silhouette",
                "fit_metric_silhouette",
                "cluster_sizes"
            ]
        ].to_string(index=False)
    )

    print("\nSTABILITY SUMMARY")

    print(summary.round(4).to_string(index=False))

    print("\nSaved supplementary stability results:", output_dir)

    return results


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
