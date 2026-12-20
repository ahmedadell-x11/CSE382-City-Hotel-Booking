"""Evaluation utilities for booking cancellation classification."""
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.classification.models import MODEL_CLASSES
from time import perf_counter

import numpy as np

from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline

from src.data.splits import get_task_data, load_splits
from src.evaluation.metrics import classification_metrics
from src.preprocessing.feature_schema import get_feature_columns


METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
)
def _validate_pipeline_identity(pipeline, model_name, representation):
    """Check that recorded identifiers match the actual pipeline."""

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn Pipeline.")

    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown classification model: {model_name}")

    if "preprocess" not in pipeline.named_steps:
        raise ValueError("Missing preprocessing step.")

    if "model" not in pipeline.named_steps:
        raise ValueError("Missing model step.")

    estimator = pipeline.named_steps["model"]
    expected_class = MODEL_CLASSES[model_name]

    if type(estimator) is not expected_class:
        raise ValueError(
            "Model identity mismatch: "
            f"expected {expected_class.__name__}, "
            f"found {type(estimator).__name__}."
        )

    reducer = pipeline.named_steps.get("reducer")

    if representation == "original":
        if reducer is not None:
            raise ValueError(
                "Representation mismatch: original pipeline "
                "must not contain a reducer."
            )

    elif representation == "pca":
        if type(reducer) is not PCA:
            raise ValueError(
                "Representation mismatch: expected PCA."
            )

    elif representation == "lda":
        if type(reducer) is not LinearDiscriminantAnalysis:
            raise ValueError(
                "Representation mismatch: expected LDA."
            )

    else:
        raise ValueError(
            f"Unsupported representation: {representation}"
        )

def _predict_binary(pipeline, X, threshold):
    """Return class predictions and class-1 probabilities."""

    # Reject invalid classification thresholds.
    if (
        isinstance(threshold, (bool, np.bool_))
        or not isinstance(threshold, (int, float, np.number))
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Decision threshold must be a finite number between 0 and 1."
        )

    classes = list(pipeline.named_steps["model"].classes_)

    if classes != [0, 1]:
        raise ValueError("Expected classifier classes [0, 1].")

    probabilities = pipeline.predict_proba(X)[:, classes.index(1)]

    predictions = (probabilities >= threshold).astype(int)

    return predictions, probabilities


def evaluate_cv(pipeline, config):
    """Evaluate a classifier on the five canonical training folds."""

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn Pipeline.")

    if not config["evaluation"]["final_test_locked"]:
        raise ValueError("The final test set must remain locked.")

    X, y = get_task_data("classification", "train", config)

    saved = load_splits(config)
    train_partition = saved["train"]

    if not np.array_equal(
        X.index.to_numpy(),
        train_partition["row_id"].to_numpy(),
    ):
        raise ValueError("Training rows do not match canonical splits.")

    cv = PredefinedSplit(
        test_fold=train_partition["cv_fold"].to_numpy()
    )

    threshold = config["task_settings"]["classification"][
        "decision_threshold"
    ]

    fold_results = []
    fold_times = []
    confusion_total = np.zeros((2, 2), dtype=int)

    for train_idx, validation_idx in cv.split(X):
        current_pipeline = clone(pipeline)

        start = perf_counter()

        current_pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
        )

        fold_times.append(perf_counter() - start)

        predictions, probabilities = _predict_binary(
            current_pipeline,
            X.iloc[validation_idx],
            threshold,
        )

        metrics = classification_metrics(
            y.iloc[validation_idx],
            predictions,
            probabilities,
        )

        fold_results.append(metrics)

        confusion_total += np.asarray(
            metrics["confusion_matrix"],
            dtype=int,
        )

    mean_metrics = {}

    for name in METRIC_NAMES:
        values = [
            result[name]
            for result in fold_results
            if result[name] is not None
        ]

        mean_metrics[name] = (
            float(np.mean(values)) if len(values) == len(fold_results)
            else None
        )

    mean_metrics["confusion_matrix"] = confusion_total.tolist()

    return {
        "metrics": mean_metrics,
        "fold_metrics": fold_results,
        "fold_fit_seconds": fold_times,
        "total_fit_seconds": float(sum(fold_times)),
    }


def evaluate_model(
    pipeline,
    model_name: str,
    config: dict,
    *,
    configuration: str,
    split: str,
    representation: str = "original",
) -> dict:
    """Evaluate a fitted classifier and return a shared result record."""

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn Pipeline.")

    if configuration not in {"baseline", "tuned"}:
        raise ValueError("Invalid configuration.")

    if representation not in {"original", "pca", "lda"}:
        raise ValueError("Invalid representation.")

    if split != "validation":
        raise ValueError(
            "Development evaluation supports validation only."
        )

    if not config["evaluation"]["final_test_locked"]:
        raise ValueError("Final test must remain locked.")

    settings = config["task_settings"]["classification"]

    if model_name not in settings["models"]:
        raise ValueError("Unknown classification model.")

    _validate_pipeline_identity(
        pipeline,
        model_name,
        representation,
    )

    X, y = get_task_data("classification", split, config)

    threshold = settings["decision_threshold"]

    predictions, probabilities = _predict_binary(
        pipeline,
        X,
        threshold,
    )

    metrics = classification_metrics(
        y,
        predictions,
        probabilities,
    )

    saved = load_splits(config)

    if not hasattr(pipeline, "training_time_seconds_"):
        raise ValueError(
            "Missing measured training time on fitted pipeline."
        )

    model = pipeline.named_steps["model"]

    baseline_parameters = settings["models"][model_name]
    search_parameters = settings["search_spaces"][model_name]

    parameter_names = set(baseline_parameters) | set(search_parameters)

    effective_parameters = {
    key: model.get_params()[key]
    for key in sorted(parameter_names)
    }

    preprocessing = pipeline.named_steps["preprocess"]

    numeric_transformer = preprocessing.named_transformers_["numeric"]

    scaled = "scaler" in numeric_transformer.named_steps

    categorical_encoder = (
        preprocessing.named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    output = (
        "sparse"
        if categorical_encoder.sparse_output
        else "dense"
    )

    return {
        "experiment_id": (
            f"classification:{model_name}:{configuration}:"
            f"{representation}:{split}:supervised"
        ),
        "task": "classification",
        "model": model_name,
        "configuration": configuration,
        "representation": representation,
        "preprocessing": (
            f"schema_v1:{'scaled' if scaled else 'unscaled'}:{output}"
        ),
        "parameters": effective_parameters,
        "evaluation_split": split,
        "metrics": metrics,
        "training_time": float(pipeline.training_time_seconds_),
        "split_hash": saved["manifest"]["split_hash"],
        "seed": config["project"]["random_state"],
        "sample_id": "supervised",
    }
