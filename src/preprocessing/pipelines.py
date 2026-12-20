
"""Reusable preprocessing and model pipeline factories."""

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.preprocessing.feature_schema import (
    get_feature_columns,
)


def build_preprocessor(
    task: str,
    config: dict,
    *,
    scale_numeric: bool = True,
    dense_output: bool = False,
) -> ColumnTransformer:
    """Build an unfitted task-specific preprocessor."""

    # Validate the exact permitted feature schema.
    get_feature_columns(task, config)

    settings = config["task_settings"][task]

    preprocessing = config["preprocessing"]

    numeric_features = settings["numeric_features"]

    categorical_features = settings["categorical_features"]

    # Verify the agreed preprocessing policies.
    expected_policies = {
        "numeric_imputation": "median",
        "categorical_imputation": "missing_token",
        "categorical_encoding": "onehot",
        "unknown_categories": "ignore",
        "numeric_scaling": "standard",
    }

    for key, expected in expected_policies.items():
        if preprocessing[key] != expected:
            raise ValueError(
                f"Unsupported preprocessing policy: {key}."
            )

    # Numerical preprocessing.
    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy=preprocessing["numeric_imputation"],
                keep_empty_features=True,
            ),
        ),
    ]

    # Scaling can be disabled for tree-based models.
    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    # Categorical preprocessing.
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=preprocessing["missing_token"],
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown=preprocessing[
                        "unknown_categories"
                    ],
                    min_frequency=preprocessing[
                        "rare_category_min_frequency"
                    ],
                    sparse_output=not dense_output,
                ),
            ),
        ]
    )

    # Combine both preprocessing branches.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense_output else 1.0,
    )

    return preprocessor


def build_model_pipeline(
    task: str,
    estimator,
    config: dict,
    *,
    reducer=None,
    scale_numeric: bool = True,
    dense_output: bool = False,
) -> Pipeline:
    """Build an unfitted preprocessing and model pipeline."""

    preprocessor = build_preprocessor(
        task=task,
        config=config,
        scale_numeric=scale_numeric,
        dense_output=dense_output,
    )

    steps = [
        ("preprocess", preprocessor),
    ]

    # Optionally insert PCA or LDA before the model.
    if reducer is not None:
        steps.append(
            ("reducer", clone(reducer))
        )

    # Preserve the model step name for hyperparameter tuning.
    steps.append(
        ("model", clone(estimator))
    )

    return Pipeline(steps=steps)
