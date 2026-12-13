"""Generate PCA visualizations and hierarchical dendrogram."""

import hashlib
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.train import prepare_data


def create_visualizations(config: dict) -> None:
    """Generate clustering figures from saved assignments."""

    settings = config["task_settings"]["clustering"]

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    artifact_dir = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
        / "clustering"
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Prepare the original common comparison sample.
    X, X_transformed, _ = prepare_data(
        config,
        full_data=False
    )

    row_ids = X.index.to_numpy()

    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    comparison = pd.read_csv(
        output_dir / "comparison_summary.csv"
    )

    if not comparison["split_hash"].eq(sample_hash).all():
        raise ValueError("Visualization sample hash mismatch.")

    assignments = pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )

    supplementary_path = (
        output_dir / "hierarchical_cosine_assignments.csv"
    )

    if supplementary_path.exists():

        supplementary = pd.read_csv(supplementary_path)

        assignments = pd.concat(
            [assignments, supplementary],
            ignore_index=True
        )

    # Fit PCA once for all six visualizations.
    pca = PCA(
        n_components=2,
        svd_solver="full"
    )

    X_2d = pca.fit_transform(X_transformed)

    joblib.dump(
        pca,
        artifact_dir / "pca_2d.joblib"
    )

    explained_variance = pca.explained_variance_ratio_

    print("PCA explained variance:")

    print("PC1:", explained_variance[0])
    print("PC2:", explained_variance[1])
    print("Total:", explained_variance.sum())

    # Generate the six PCA scatter plots.
    algorithms = [
        "kmeans",
        "gmm",
        "agglomerative"
    ]

    configurations = ["baseline", "tuned"]

    display_names = {
        "kmeans": "K-Means",
        "gmm": "Gaussian Mixture Model",
        "agglomerative": "Agglomerative"
    }

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15, 17),
        sharex=True,
        sharey=True
    )

    for i, algorithm in enumerate(algorithms):

        for j, configuration in enumerate(configurations):

            ax = axes[i, j]

            subset = assignments[
                (assignments["algorithm"] == algorithm)
                & (assignments["configuration"] == configuration)
                & (assignments["sample_id"] == "common_sample")
            ]

            if (
                len(subset) != len(row_ids)
                or subset["row_id"].duplicated().any()
            ):
                raise ValueError(
                    f"Invalid assignments for {algorithm} "
                    f"{configuration}."
                )

            aligned = (
                subset.set_index("row_id")
                .reindex(row_ids)
            )

            if aligned["label"].isna().any():
                raise ValueError("Missing cluster assignments.")

            labels = aligned["label"].to_numpy()

            for label in np.unique(labels):

                mask = labels == label

                ax.scatter(
                    X_2d[mask, 0],
                    X_2d[mask, 1],
                    s=9,
                    alpha=0.55,
                    label=f"Cluster {label}"
                )

            result = comparison[
                (comparison["algorithm"] == algorithm)
                & (comparison["configuration"] == configuration)
            ].iloc[0]

            configuration_name = (
                "Optimized"
                if configuration == "tuned"
                else "Baseline"
            )

            ax.set_title(
                f"{display_names[algorithm]} - {configuration_name}\n"
                f"Silhouette: {result['silhouette']:.4f} | "
                f"{result['status'].capitalize()}"
            )

            ax.set_xlabel(
                f"PC1 ({explained_variance[0]:.1%} variance)"
            )

            ax.set_ylabel(
                f"PC2 ({explained_variance[1]:.1%} variance)"
            )

            ax.legend(
                loc="best",
                fontsize=8
            )

            ax.grid(alpha=0.2)

    fig.suptitle(
        "Hotel Booking Clustering - PCA Comparison\n"
        "Common sample: 5,000 bookings",
        fontsize=17
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(
        output_dir / "clusters_2d.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("PCA comparison figure saved successfully.")

    # Generate a deterministic hierarchical dendrogram.
    hierarchical_result = comparison[
        (comparison["algorithm"] == "agglomerative")
        & (comparison["configuration"] == "tuned")
    ].iloc[0]

    parameters = json.loads(
        hierarchical_result["parameters"]
    )

    linkage_method = parameters["linkage"]
    distance_metric = parameters["metric"]

    sample_size = min(
        settings["dendrogram_sample_size"],
        len(X_transformed)
    )

    rng = np.random.default_rng(
        config["project"]["random_state"]
    )

    selected_positions = np.sort(
        rng.choice(
            len(X_transformed),
            size=sample_size,
            replace=False
        )
    )

    dendrogram_data = X_transformed[selected_positions]

    linkage_matrix = linkage(
        dendrogram_data,
        method=linkage_method,
        metric=distance_metric
    )

    fig, ax = plt.subplots(figsize=(15, 8))

    dendrogram(
        linkage_matrix,
        no_labels=True,
        ax=ax
    )

    ax.set_title(
        "Hierarchical Clustering Dendrogram\n"
        f"Linkage: {linkage_method} | "
        f"Distance: {distance_metric} | "
        f"Sample: {sample_size} bookings\n"
        f"Configuration status: {hierarchical_result['status']}"
    )

    ax.set_xlabel("Sampled hotel bookings")
    ax.set_ylabel("Linkage distance")

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "dendrogram.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Dendrogram saved successfully.")
    print("Dendrogram sample size:", sample_size)
    print("All clustering visualizations generated successfully.")


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    create_visualizations(config)