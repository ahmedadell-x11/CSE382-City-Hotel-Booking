"""PCA construction and memory-safe dimensionality reduction."""

import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.pipelines import build_model_pipeline


# Maximum estimated size of one dense encoded matrix: 512 MiB.
MAX_DENSE_BYTES = 512 * 1024**2


def build_pca(config: dict) -> PCA:
    """Return an unfitted PCA reducer."""

    settings = config["task_settings"]["dimensionality_reduction"]

    variance_target = settings["pca_variance_target"]

    if variance_target != 0.95:
        raise ValueError(
            "PCA must retain 95% of the explained variance."
        )

    return PCA(
        n_components=variance_target,
        svd_solver="full",
    )


def estimate_dense_bytes(
    n_rows: int,
    n_features: int,
) -> int:
    """Estimate the memory required by a float64 dense matrix."""

    if n_rows < 0 or n_features < 0:
        raise ValueError("Matrix dimensions cannot be negative.")

    return n_rows * n_features * 8


def check_dense_memory(
    n_rows: int,
    n_features: int,
) -> None:
    """Reject excessively large dense matrices before allocation."""

    required = estimate_dense_bytes(
        n_rows,
        n_features,
    )

    if required > MAX_DENSE_BYTES:

        required_mib = required / 1024**2
        limit_mib = MAX_DENSE_BYTES / 1024**2

        raise MemoryError(
            f"Dense preprocessing requires up to "
            f"{required_mib:.2f} MiB; "
            f"configured limit is {limit_mib:.2f} MiB."
        )


class GuardedDensePreprocessor(ColumnTransformer):
    """Shared preprocessing with a pre-allocation memory safeguard."""

    def fit_transform(self, X, y=None, **params):

        columns = {
            name: features
            for name, _, features in self.transformers
        }

        # Each numerical column produces one output feature.
        width = len(columns["numeric"])

        # Conservatively estimate categorical encoded width.
        # Rare-category grouping can reduce this width.
        for column in columns["categorical"]:

            width += X[column].nunique(dropna=True)

            if X[column].isna().any():
                width += 1

        # Check before dense preprocessing is allocated.
        check_dense_memory(
            len(X),
            width,
        )

        return super().fit_transform(
            X,
            y,
            **params,
        )

    def transform(self, X, **params):

        # Use the fitted encoded feature count.
        width = len(self.get_feature_names_out())

        check_dense_memory(
            len(X),
            width,
        )

        return super().transform(
            X,
            **params,
        )


def build_pca_pipeline(
    task: str,
    estimator,
    config: dict,
) -> Pipeline:
    """Construct an unfitted preprocessing-PCA-model pipeline."""

    if task not in {"regression", "classification"}:
        raise ValueError(
            "PCA experiments require a supervised task."
        )

    pipeline = build_model_pipeline(
        task=task,
        estimator=estimator,
        config=config,
        reducer=build_pca(config),
        scale_numeric=True,
        dense_output=True,
    )

    # Preserve the shared preprocessing configuration while
    # adding memory checks before dense matrix allocation.
    preprocessor = pipeline.named_steps["preprocess"]

    guarded_preprocessor = GuardedDensePreprocessor(
        **preprocessor.get_params(deep=False)
    )

    pipeline.set_params(
        preprocess=guarded_preprocessor
    )

    return pipeline


def summarize_pca(pipeline: Pipeline) -> dict:
    """Extract explained variance from a fitted PCA pipeline."""

    reducer = pipeline.named_steps["reducer"]

    check_is_fitted(reducer)

    explained_variance = reducer.explained_variance_ratio_

    cumulative_variance = np.cumsum(
        explained_variance
    )

    return {
        "original_features": int(
            reducer.n_features_in_
        ),
        "n_components": int(
            reducer.n_components_
        ),
        "explained_variance_ratio": (
            explained_variance.tolist()
        ),
        "cumulative_explained_variance": (
            cumulative_variance.tolist()
        ),
        "total_explained_variance": float(
            cumulative_variance[-1]
        ),
    }