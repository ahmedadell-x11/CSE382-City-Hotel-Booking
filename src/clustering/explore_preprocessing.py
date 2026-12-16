"""Reproduce the provisional hierarchical preprocessing investigation.

Uses the original common sample and search grid, with Euclidean evaluation in
both representations. Does not modify official outputs, models or config.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.clustering.models import get_model
from src.data.splits import get_task_data
from src.evaluation.metrics import clustering_metrics
from src.preprocessing.pipelines import build_preprocessor
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


LOG_FEATURES = ("PreviousBookingsNotCanceled", "PreviousCancellations")


def alternative_representation(sample, preprocessor, numeric_features):
    """Compress historical counts and retain the imputed baby count unscaled."""
    original = np.asarray(preprocessor.transform(sample), dtype=float)
    alternative = original.copy()
    names = list(preprocessor.get_feature_names_out())
    imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    imputed = pd.DataFrame(
        imputer.transform(sample[numeric_features]),
        columns=numeric_features,
        index=sample.index,
    )
    for feature in (*LOG_FEATURES, "Babies"):
        values = imputed[feature].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid imputed counts: {feature}")
        col = names.index("numeric__" + feature)
        alternative[:, col] = np.log1p(values) if feature in LOG_FEATURES else values
    if not np.isfinite(alternative).all():
        raise ValueError("Nonfinite transformed features.")
    return original, alternative


def load_experiment_sample(config):
    """Verify persisted sample identity and original search provenance."""
    settings = config["task_settings"]["clustering"]
    source = PROJECT_ROOT / config["paths"]["outputs"] / "clustering"
    sample_path = source / "sample_indices.csv"
    sample_hash = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    indices = pd.read_csv(sample_path)
    X, y = get_task_data("clustering", "all", config)
    if y is not None:
        raise ValueError("Unexpected supervised target.")
    expected = X.sort_index().sample(
        n=settings["comparison_sample_size"],
        replace=False,
        random_state=config["project"]["random_state"],
    ).sort_index()
    if indices["row_id"].tolist() != expected.index.tolist():
        raise ValueError("Persisted sample differs from deterministic sample.")
    if not expected.index.is_unique or not indices["sample_id"].eq("common_sample").all():
        raise ValueError("Invalid common sample.")
    records = json.loads((source / "search_results.json").read_text(encoding="utf-8"))
    if not records or not all(r["split_hash"] == sample_hash for r in records):
        raise ValueError("Original search sample hash mismatch.")
    original_search = next(r for r in records if r["model"] == "agglomerative")
    if original_search["search_space"] != settings["search_spaces"]["agglomerative"]:
        raise ValueError("Configured grid differs from the original experiment.")
    if settings["min_cluster_fraction"] != 0.01:
        raise ValueError("Expected original 1% minimum cluster fraction.")
    return expected, sample_hash


def run_exploration(config, output_dir):
    """Evaluate the unchanged original hierarchical grid in a new representation."""
    output_dir = Path(output_dir).resolve()
    official = (PROJECT_ROOT / config["paths"]["outputs"] / "clustering").resolve()
    artifacts = (PROJECT_ROOT / config["paths"]["artifacts"]).resolve()
    if output_dir == official or (official in output_dir.parents and output_dir != official / "exploratory_preprocessing"):
        raise ValueError("Use a separate exploratory output directory.")
    if output_dir == artifacts or artifacts in output_dir.parents:
        raise ValueError("Do not write exploratory outputs into artifacts.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Choose an empty directory to preserve previous results.")
    settings = config["task_settings"]["clustering"]
    sample, sample_hash = load_experiment_sample(config)
    preprocessor = build_preprocessor("clustering", config, scale_numeric=True, dense_output=True)
    preprocessor.fit(sample)
    original, adjusted = alternative_representation(sample, preprocessor, settings["numeric_features"])
    records, accepted_labels = [], {}
    for params in ParameterGrid(settings["search_spaces"]["agglomerative"]):
        record = dict(params)
        if params["linkage"] == "ward" and params["metric"] != "euclidean":
            records.append({**record, "status": "incompatible", "reason": "Ward requires Euclidean distance"})
            continue
        try:
            model = get_model("agglomerative", config).set_params(**params)
            start = perf_counter()
            labels = model.fit_predict(adjusted)
            elapsed = perf_counter() - start
            a = clustering_metrics(adjusted, labels)
            o = clustering_metrics(original, labels)
        except Exception as exc:
            records.append({**record, "status": "fit_or_evaluation_failed", "reason": f"{type(exc).__name__}: {exc}"})
            print(params, "FAILED", str(exc), flush=True)
            continue
        sizes = a["cluster_sizes"]
        smallest = min(sizes.values())
        valid = (a["n_clusters"] >= 2 and smallest / len(sample) >= settings["min_cluster_fraction"]
                 and all(v is not None and np.isfinite(v) for v in (a["silhouette"], a["davies_bouldin"])))
        record.update(adjusted_silhouette=a["silhouette"], adjusted_davies_bouldin=a["davies_bouldin"],
                      original_space_silhouette=o["silhouette"], original_space_davies_bouldin=o["davies_bouldin"],
                      smallest_cluster=smallest, cluster_sizes=str(sizes), training_time=elapsed,
                      status="accepted" if valid else "rejected",
                      reason="" if valid else ("Minimum cluster size not met" if smallest / len(sample) < settings["min_cluster_fraction"] else "Invalid internal metrics"))
        records.append(record)
        if valid:
            accepted_labels[(params["linkage"], params["metric"], params["n_clusters"])] = labels.copy()
        print(params, "| Silhouette:", a["silhouette"], "| Smallest:", smallest, "|", record["status"], flush=True)
    results = pd.DataFrame(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "alternative_preprocessing_search.csv", index=False, lineterminator="\n")
    (output_dir / "sample_hash.txt").write_text(sample_hash, encoding="utf-8")
    ranked = results[results["status"] == "accepted"].sort_values(
        ["adjusted_silhouette", "adjusted_davies_bouldin"], ascending=[False, True]) if accepted_labels else pd.DataFrame()
    print("\nSEARCH SUMMARY\n", results["status"].value_counts().to_string())
    if not ranked.empty:
        best = ranked.iloc[0]
        labels = accepted_labels[(best["linkage"], best["metric"], int(best["n_clusters"]))]
        profile = sample.assign(cluster=labels)
        means = profile.groupby("cluster")[settings["numeric_features"]].mean().round(3)
        means.to_csv(output_dir / "numerical_profiles.csv", lineterminator="\n")
        pd.DataFrame({"row_id": sample.index, "label": labels}).to_csv(
            output_dir / "best_exploratory_assignments.csv", index=False, lineterminator="\n")
        categorical = []
        for feature in settings["categorical_features"]:
            proportions = pd.crosstab(profile["cluster"], profile[feature].fillna("__MISSING__"), normalize="index")
            for cluster, row in proportions.iterrows():
                for category, fraction in row.items():
                    categorical.append({"cluster": cluster, "feature": feature, "category": category, "fraction": fraction})
        pd.DataFrame(categorical).to_csv(output_dir / "categorical_profiles.csv", index=False, lineterminator="\n")
        print("\nBEST EXPLORATORY CONFIGURATION\n", best.to_string())
        print("\nNUMERICAL PROFILES\n", means.T.to_string())
    else:
        print("No accepted exploratory configuration.")
    print("Saved provisional outputs:", output_dir)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run_exploration(load_config_for_tasks(["clustering"]), args.output_dir)
