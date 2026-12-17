"""LDA construction and memory-safe classification pipelines."""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.preprocessing.pipelines import build_model_pipeline
from src.features.pca import GuardedDensePreprocessor


def build_lda(config: dict) -> LinearDiscriminantAnalysis:
    """Return an unfitted LDA dimensionality reducer."""

    settings = config["task_settings"]["dimensionality_reduction"]

    n_components = settings["lda_components"]

    if type(n_components) is not int or n_components != 1:
        raise ValueError(
            "Binary classification requires one LDA component."
        )

    return LinearDiscriminantAnalysis(
        n_components=n_components,
        solver="svd",
    )


def build_lda_pipeline(
    task: str,
    estimator,
    config: dict,
) -> Pipeline:
    """Construct an unfitted preprocessing-LDA-model pipeline."""

    if task != "classification":
        raise ValueError(
            "LDA is restricted to classification experiments."
        )

    pipeline = build_model_pipeline(
        task=task,
        estimator=estimator,
        config=config,
        reducer=build_lda(config),
        scale_numeric=True,
        dense_output=True,
    )

    # Reuse the dense memory safeguard implemented for PCA.
    preprocessor = pipeline.named_steps["preprocess"]

    guarded_preprocessor = GuardedDensePreprocessor(
        **preprocessor.get_params(deep=False)
    )

    pipeline.set_params(
        preprocess=guarded_preprocessor
    )

    return pipeline