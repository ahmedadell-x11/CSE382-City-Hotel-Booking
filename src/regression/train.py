"""Training utilities for regression models."""

from time import perf_counter

from sklearn.pipeline import Pipeline

from src.data.splits import get_task_data
from src.preprocessing.pipelines import build_model_pipeline
from src.regression.models import get_model


def train_model(
    model_name: str,
    config: dict,
    *,
    params: dict | None = None,
    split: str = "train",
) -> Pipeline:
    """Fit and return a regression pipeline.

    Parameters
    ----------
    model_name : str
        Exact regression model identifier.
    config : dict
        Loaded project configuration.
    params : dict or None, optional
        Unprefixed estimator parameters overriding baseline settings.
    split : str, optional
        Training partition: 'train' or 'train_validation'.

    Returns
    -------
    Pipeline
        Fitted preprocessing and regression model pipeline.

    Raises
    ------
    ValueError
        If the model, training split or parameters are invalid.
    PermissionError
        If combined training and validation fitting is requested
        while the final test lock is active.
    """

    # Restrict fitting to legitimate training partitions.
    if split not in {"train", "train_validation"}:
        raise ValueError(
            f"Invalid regression training split: {split!r}. "
            "Expected 'train' or 'train_validation'."
        )

    # Preserve validation independence until final selection.
    if (
        split == "train_validation"
        and config["evaluation"]["final_test_locked"]
    ):
        raise PermissionError(
            "Combined training and validation fitting is "
            "not allowed while the final test lock is active."
        )

    # Construct a fresh estimator using the baseline configuration.
    estimator = get_model(model_name, config)

    # Apply optional tuned parameters without changing the config.
    if params is not None:
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary or None.")

        if any(
            not isinstance(key, str) or key.startswith("model__")
            for key in params
        ):
            raise ValueError(
                "Estimator parameters must use unprefixed string keys."
            )

        estimator.set_params(**params)

    # Retrieve the canonical training features and ADR targets.
    X_train, y_train = get_task_data(
        "regression",
        split,
        config,
    )

    # Build a fresh preprocessing and model pipeline.
    pipeline = build_model_pipeline(
        task="regression",
        estimator=estimator,
        config=config,
        scale_numeric=(model_name == "ridge"),
        dense_output=False,
    )

    # Measure actual fitting time.
    start = perf_counter()

    pipeline.fit(X_train, y_train)

    pipeline.fit_seconds_ = perf_counter() - start

    return pipeline
