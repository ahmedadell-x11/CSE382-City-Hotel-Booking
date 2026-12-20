"""Export and verify fitted clustering artifacts."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.clustering.train import prepare_data
from src.clustering.models import get_model
from src.clustering.selection import select_candidate, selection_record
from src.clustering.preprocessing import AdjustedClusteringPreprocessor


def _verify_assignments(
    model,
    X_transformed,
    row_ids,
    assignments
):
    """Check fitted model labels against persisted assignments."""

    if assignments["row_id"].duplicated().any():
        raise ValueError("Duplicate assignment row IDs.")

    expected = (
        assignments.set_index("row_id")
        .reindex(row_ids)["label"]
    )

    if len(assignments) != len(row_ids) or expected.isna().any():
        raise ValueError("Missing cluster assignments.")

    if hasattr(model, "labels_"):
        actual = model.labels_
    else:
        actual = model.predict(X_transformed)

    np.testing.assert_array_equal(
        actual,
        expected.to_numpy()
    )


def export_artifacts(config: dict) -> None:
    """Export selected common-sample clustering models."""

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

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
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

    # Fit the shared common-sample preprocessor.
    X, X_transformed, preprocessor = prepare_data(
        config,
        full_data=False,
        adjusted=True
    )

    row_ids = X.index.to_numpy()

    sample_hash = hashlib.sha256(
        (output_dir / "sample_indices.csv").read_bytes()
    ).hexdigest()

    for record in search_results:

        if record["split_hash"] != sample_hash:
            raise ValueError("Artifact sample hash mismatch.")

    assignments = pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )

    # 1. Export common-sample preprocessor.
    preprocessor_path = (
        artifact_dir / "preprocessor.joblib"
    )

    joblib.dump(
        preprocessor,
        preprocessor_path
    )

    loaded_preprocessor = joblib.load(
        preprocessor_path
    )

    np.testing.assert_allclose(
        X_transformed,
        loaded_preprocessor.transform(X)
    )

    print("Common-sample preprocessor reload passed.")

    # 2. Export optimized GMM.
    gmm_selected = select_candidate(searches["gmm"])

    gmm = get_model("gmm", config)

    gmm.set_params(
        **gmm_selected["params"]
    )

    gmm.fit(X_transformed)

    if not gmm.converged_:
        raise ValueError("GMM failed to converge.")

    gmm_assignments = assignments[
        (assignments["algorithm"] == "gmm")
        & (assignments["configuration"] == "tuned")
        & (assignments["sample_id"] == "common_sample")
    ]

    _verify_assignments(
        gmm,
        X_transformed,
        row_ids,
        gmm_assignments
    )

    gmm_path = artifact_dir / "gmm.joblib"

    joblib.dump(gmm, gmm_path)

    loaded_gmm = joblib.load(gmm_path)

    _verify_assignments(
        loaded_gmm,
        X_transformed,
        row_ids,
        gmm_assignments
    )

    np.testing.assert_allclose(
        gmm.predict_proba(X_transformed),
        loaded_gmm.predict_proba(X_transformed)
    )

    print("GMM artifact reload passed.")
    print("GMM components:", loaded_gmm.n_components)

    # 3. Export the approved Ward hierarchical model.
    hierarchical_selected = select_candidate(
        searches["agglomerative"]
    )

    hierarchical = get_model(
        "agglomerative",
        config
    )

    hierarchical.set_params(
        **hierarchical_selected["params"]
    )

    hierarchical.fit(X_transformed)

    hierarchical_assignments = assignments[
        (assignments["algorithm"] == "agglomerative")
        & (assignments["configuration"] == "tuned")
        & (assignments["sample_id"] == "common_sample")
    ]

    _verify_assignments(
        hierarchical,
        X_transformed,
        row_ids,
        hierarchical_assignments
    )

    # Save the approved hierarchical artifact.
    hierarchical_path = (
        artifact_dir / "agglomerative.joblib"
    )

    joblib.dump(
        hierarchical,
        hierarchical_path
    )

    loaded_hierarchical = joblib.load(
        hierarchical_path
    )

    _verify_assignments(
        loaded_hierarchical,
        X_transformed,
        row_ids,
        hierarchical_assignments
    )

    # Agglomerative must not expose unsupported prediction.
    if hasattr(loaded_hierarchical, "predict"):
        raise ValueError(
            "Unexpected hierarchical predict method."
        )

    print("Hierarchical artifact reload passed.")
    print(
        "Hierarchical clusters:",
        loaded_hierarchical.n_clusters
    )
    print("Hierarchical status: SELECTED")

    # 4. Verify existing full-data K-Means.
    kmeans = joblib.load(
        artifact_dir / "kmeans.joblib"
    )

    if not isinstance(
        kmeans.named_steps["preprocess"],
        AdjustedClusteringPreprocessor
    ):
        raise ValueError("Full-data K-Means preprocessing mismatch.")

    full_assignments = assignments[
        (assignments["algorithm"] == "kmeans")
        & (assignments["configuration"] == "tuned")
        & (assignments["sample_id"] == "full_data")
    ]

    expected_kmeans = (
        full_assignments.set_index("row_id")
        .reindex(row_ids)["label"]
    )

    if expected_kmeans.isna().any():
        raise ValueError("Missing full-data assignments.")

    np.testing.assert_array_equal(
        kmeans.predict(X),
        expected_kmeans.to_numpy()
    )

    print("Full-data K-Means artifact verified.")

    # 5. Verify existing fitted PCA.
    pca = joblib.load(
        artifact_dir / "pca_2d.joblib"
    )

    projected = pca.transform(X_transformed)

    if projected.shape != (len(X), 2):
        raise ValueError("Invalid PCA projection shape.")

    if not np.isfinite(projected).all():
        raise ValueError("Nonfinite PCA projection.")

    print("PCA artifact verified.")

    print("\nArtifact export summary:")

    for filename in [
        "preprocessor.joblib",
        "kmeans.joblib",
        "gmm.joblib",
        "agglomerative.joblib",
        "pca_2d.joblib"
    ]:

        path = artifact_dir / filename

        print(
            filename,
            "| Size:",
            path.stat().st_size,
            "bytes"
        )

    print("\nAll artifact reload checks passed.")
    print("Sample SHA-256:", sample_hash)


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    export_artifacts(config)