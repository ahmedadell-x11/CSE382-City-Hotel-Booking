"""Training functions for City Hotel booking cancellation classification."""

from time import perf_counter

from sklearn.pipeline import Pipeline

from src.classification.models import get_model
from src.data.splits import get_task_data
from src.preprocessing.pipelines import build_model_pipeline


def train_model(
    model_name: str,
    config: dict,
    *,
    params: dict | None = None,
    split: str = "train",
) -> Pipeline:
    """
    Train a classification model using the shared preprocessing pipeline.

    Parameters
    ----------
    model_name : str
        Classification model identifier:
        - logistic_regression
        - decision_tree
        - random_forest

    config : dict
        Validated project configuration.

    params : dict | None
        Optional hyperparameter overrides.
        Parameter names must not include the 'model__' prefix.

    split : str
        Dataset partition used for training:
        - train
        - train_validation

    Returns
    -------
    Pipeline
        Fully fitted preprocessing and classification pipeline.
    """

    # --------------------------------------------------
    # 1. Validate training split
    # --------------------------------------------------

    if split not in ("train", "train_validation"):
        raise ValueError(
            "Training only supports 'train' or 'train_validation'."
        )

    # Prevent premature final refitting.
    if split == "train_validation":
        raise PermissionError(
            "Train+validation refitting requires the approved "
            "final evaluation workflow."
        )

    # --------------------------------------------------
    # 2. Construct the classification model
    # --------------------------------------------------

    model = get_model(model_name, config)

    # Apply optional hyperparameter overrides.
    if params is not None:
        if not isinstance(params, dict):
            raise TypeError("params must be a dictionary or None.")

        if any(key.startswith("model__") for key in params):
            raise ValueError(
                "Use unprefixed estimator parameter names."
            )

        model.set_params(**params)

    # --------------------------------------------------
    # 3. Load the canonical training data
    # --------------------------------------------------

    X_train, y_train = get_task_data(
        task="classification",
        split=split,
        config=config,
    )

    # --------------------------------------------------
    # 4. Build the preprocessing + model pipeline
    # --------------------------------------------------

    # Logistic Regression benefits from numerical scaling.
    # Tree-based classifiers do not require numerical scaling.
    scale_numeric = model_name == "logistic_regression"

    pipeline = build_model_pipeline(
        task="classification",
        estimator=model,
        config=config,
        scale_numeric=scale_numeric,
    )

    # --------------------------------------------------
    # 5. Train and measure execution time
    # --------------------------------------------------

    start = perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = perf_counter() - start

    # Store measured training duration for experiment logging.
    pipeline.training_time_seconds_ = float(elapsed)

    # --------------------------------------------------
    # 6. Return the fitted pipeline
    # --------------------------------------------------

    return pipeline