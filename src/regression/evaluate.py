"""Regression evaluation using canonical partitions and CV folds."""

import math

import numpy as np

from sklearn.model_selection import (
    PredefinedSplit,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data.splits import (
    get_task_data,
    load_splits,
)
from src.evaluation.metrics import regression_metrics
from src.regression.models import get_model


def _validate_pipeline(
    pipeline: Pipeline,
    model_name: str,
    config: dict,
    configuration: str,
    representation: str,
) -> None:
    """Validate regression evaluation identifiers."""

    if configuration not in {"baseline", "tuned"}:
        raise ValueError("Invalid regression configuration.")

    if representation not in {"original", "pca"}:
        raise ValueError("Invalid regression representation.")

    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a scikit-learn Pipeline.")

    expected_steps = (
        ["preprocess", "model"]
        if representation == "original"
        else ["preprocess", "reducer", "model"]
    )

    if list(pipeline.named_steps) != expected_steps:
        raise ValueError(
            "Pipeline steps do not match the representation."
        )

    expected_model = get_model(model_name, config)
    estimator = pipeline.named_steps["model"]

    if type(estimator) is not type(expected_model):
        raise ValueError(
            "Estimator does not match the requested model."
        )

    if configuration == "baseline":
        if (
            estimator.get_params(deep=False)
            != expected_model.get_params(deep=False)
        ):
            raise ValueError(
                "Baseline parameters do not match the configuration."
            )


def _preprocessing_id(
    pipeline: Pipeline,
    config: dict,
) -> str:
    """Return the shared preprocessing identifier."""

    preprocessor = pipeline.named_steps["preprocess"]

    transformers = {
        name: transformer
        for name, transformer, _ in preprocessor.transformers
    }

    numeric_pipeline = transformers["numeric"]

    categorical_pipeline = transformers["categorical"]

    scaled = "scaler" in numeric_pipeline.named_steps

    encoder = categorical_pipeline.named_steps["encoder"]

    scale_name = "scaled" if scaled else "unscaled"

    output_name = (
        "sparse" if encoder.sparse_output else "dense"
    )

    version = config["project"]["schema_version"]

    return f"schema_v{version}:{scale_name}:{output_name}"


def _build_record(
    pipeline: Pipeline,
    model_name: str,
    config: dict,
    *,
    configuration: str,
    representation: str,
    split: str,
    metrics: dict,
    training_time: float,
    split_hash: str,
) -> dict:
    """Construct one standardized regression results record."""

    training_time = float(training_time)

    if (
        not math.isfinite(training_time)
        or training_time < 0
    ):
        raise ValueError("Invalid training runtime.")

    experiment_id = ":".join([
        "regression",
        model_name,
        configuration,
        representation,
        split,
        "supervised",
    ])

    return {
        "experiment_id": experiment_id,
        "task": "regression",
        "model": model_name,
        "configuration": configuration,
        "representation": representation,
        "preprocessing": _preprocessing_id(
            pipeline, config
        ),
        "parameters": pipeline.named_steps[
            "model"
        ].get_params(deep=False),
        "evaluation_split": split,
        "metrics": metrics,
        "training_time": training_time,
        "split_hash": split_hash,
        "seed": config["project"]["random_state"],
        "sample_id": "supervised",
    }


def evaluate_cv(
    pipeline: Pipeline,
    model_name: str,
    config: dict,
    *,
    configuration: str = "baseline",
    representation: str = "original",
) -> dict:
    """Evaluate a regression pipeline using canonical CV folds."""

    _validate_pipeline(
        pipeline,
        model_name,
        config,
        configuration,
        representation,
    )

    if not config["evaluation"]["final_test_locked"]:
        raise PermissionError(
            "Development CV requires the final test set "
            "to remain locked."
        )

    X, y = get_task_data(
        "regression", "train", config
    )

    saved = load_splits(config)

    training_rows = saved["train"]

    # Verify canonical row order and target alignment.
    if not np.array_equal(
        X.index.to_numpy(),
        training_rows["row_id"].to_numpy(),
    ):
        raise ValueError(
            "Training rows do not match canonical order."
        )

    if not X.index.equals(y.index):
        raise ValueError(
            "Training features and targets are misaligned."
        )

    fold_ids = training_rows["cv_fold"].to_numpy(
        dtype=int
    )

    expected_folds = config["evaluation"]["cv_folds"]

    if set(fold_ids) != set(range(expected_folds)):
        raise ValueError("Invalid canonical CV folds.")

    cv = PredefinedSplit(test_fold=fold_ids)

    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    # Each fold independently fits a cloned pipeline.
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=config["evaluation"]["n_jobs"],
        error_score="raise",
        return_train_score=False,
    )

    # Convert negative error scores to positive errors.
    metrics = {
        "mae": float(-np.mean(scores["test_mae"])),
        "mse": float(-np.mean(scores["test_mse"])),
        "rmse": float(-np.mean(scores["test_rmse"])),
        "r2": float(np.mean(scores["test_r2"])),
    }

    if not all(
        math.isfinite(value)
        for value in metrics.values()
    ):
        raise ValueError("Nonfinite CV metrics detected.")

    # Sum of the measured fitting durations across folds.
    training_time = float(
        np.sum(scores["fit_time"])
    )

    return _build_record(
        pipeline,
        model_name,
        config,
        configuration=configuration,
        representation=representation,
        split="cv",
        metrics=metrics,
        training_time=training_time,
        split_hash=saved["manifest"]["split_hash"],
    )


def evaluate_model(
    pipeline: Pipeline,
    model_name: str,
    config: dict,
    *,
    configuration: str,
    split: str,
    representation: str = "original",
) -> dict:
    """Evaluate a fitted regression pipeline without refitting."""

    if split not in {"train", "validation", "test"}:
        raise ValueError("Invalid regression evaluation split.")

    if (
        split == "test"
        and config["evaluation"]["final_test_locked"]
    ):
        raise PermissionError(
            "The final test set is locked."
        )

    _validate_pipeline(
        pipeline,
        model_name,
        config,
        configuration,
        representation,
    )

    check_is_fitted(
        pipeline.named_steps["preprocess"]
    )

    check_is_fitted(
        pipeline.named_steps["model"]
    )

    if "reducer" in pipeline.named_steps:
        check_is_fitted(
            pipeline.named_steps["reducer"]
        )

    # Require an observed fitting duration.
    if not hasattr(pipeline, "fit_seconds_"):
        raise ValueError(
            "Pipeline is missing its measured fitting time."
        )

    X, y = get_task_data(
        "regression", split, config
    )

    if not X.index.equals(y.index):
        raise ValueError(
            "Evaluation features and targets are misaligned."
        )

    # Predict using the already fitted pipeline.
    predictions = pipeline.predict(X)

    metrics = regression_metrics(y, predictions)

    saved = load_splits(config)

    return _build_record(
        pipeline,
        model_name,
        config,
        configuration=configuration,
        representation=representation,
        split=split,
        metrics=metrics,
        training_time=pipeline.fit_seconds_,
        split_hash=saved["manifest"]["split_hash"],
    )
