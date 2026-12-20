
"""Tests for the shared feature schema and preprocessing."""

from copy import deepcopy

import pytest

from src.preprocessing.feature_schema import (
    get_feature_columns,
)


@pytest.fixture
def feature_config():
    """Temporary task configuration matching the handbook."""

    numeric = [
        "LeadTime",
        "ArrivalDateYear",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
    ]

    categorical = [
        "ArrivalDateMonth",
        "Meal",
        "Country",
        "MarketSegment",
        "DistributionChannel",
        "IsRepeatedGuest",
        "ReservedRoomType",
    ]

    supervised = {
        "numeric_features": numeric,
        "categorical_features": categorical,
    }

    return {
        "task_settings": {
            "regression": deepcopy(supervised),
            "classification": deepcopy(supervised),
            "clustering": {
                "numeric_features": [
                    "LeadTime",
                    "StaysInWeekendNights",
                    "StaysInWeekNights",
                    "Adults",
                    "Children",
                    "Babies",
                    "PreviousCancellations",
                    "PreviousBookingsNotCanceled",
                ],
                "categorical_features": [
                    "ArrivalDateMonth",
                    "Meal",
                    "MarketSegment",
                    "DistributionChannel",
                    "IsRepeatedGuest",
                    "ReservedRoomType",
                ],
            },
        }
    }


@pytest.mark.parametrize(
    "task, expected_count",
    [
        ("regression", 18),
        ("classification", 18),
        ("clustering", 14),
    ],
)
def test_feature_counts(
    feature_config,
    task,
    expected_count,
):
    features = get_feature_columns(task, feature_config)

    assert len(features) == expected_count


def test_supervised_features_match(feature_config):
    regression = get_feature_columns(
        "regression",
        feature_config,
    )

    classification = get_feature_columns(
        "classification",
        feature_config,
    )

    assert regression == classification


@pytest.mark.parametrize(
    "task",
    [
        "regression",
        "classification",
        "clustering",
    ],
)
@pytest.mark.parametrize(
    "forbidden",
    [
        "ADR",
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "row_id",
    ],
)
def test_forbidden_features(
    feature_config,
    task,
    forbidden,
):
    feature_config["task_settings"][task][
        "numeric_features"
    ].append(forbidden)

    with pytest.raises(ValueError, match="Forbidden"):
        get_feature_columns(task, feature_config)


def test_wrong_feature_order(feature_config):
    numeric = feature_config["task_settings"][
        "regression"
    ]["numeric_features"]

    numeric.reverse()

    with pytest.raises(ValueError, match="schema mismatch"):
        get_feature_columns("regression", feature_config)


def test_missing_feature(feature_config):
    feature_config["task_settings"]["classification"][
        "numeric_features"
    ].remove("Adults")

    with pytest.raises(ValueError, match="schema mismatch"):
        get_feature_columns(
            "classification",
            feature_config,
        )


def test_duplicate_feature(feature_config):
    feature_config["task_settings"]["clustering"][
        "numeric_features"
    ].append("Adults")

    with pytest.raises(ValueError, match="Duplicate"):
        get_feature_columns(
            "clustering",
            feature_config,
        )


def test_unknown_source_column(feature_config):
    feature_config["task_settings"]["regression"][
        "numeric_features"
    ].append("UnknownColumn")

    with pytest.raises(ValueError, match="Unknown source"):
        get_feature_columns(
            "regression",
            feature_config,
        )


def test_unknown_task(feature_config):
    with pytest.raises(ValueError, match="Unknown task"):
        get_feature_columns(
            "invalid_task",
            feature_config,
        )


def test_missing_task_configuration():
    with pytest.raises(
        ValueError,
        match="Task configuration is missing",
    ):
        get_feature_columns("regression", {})


# Shared preprocessing pipeline tests.

import numpy as np
import pandas as pd
import joblib

from scipy import sparse

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.utils.config import _read_yaml

from src.preprocessing.pipelines import (
    build_preprocessor,
    build_model_pipeline,
)


@pytest.fixture
def pipeline_config(feature_config):
    """Complete base settings with synthetic task configuration."""

    config = _read_yaml("config.yaml")

    config["task_settings"] = feature_config["task_settings"]

    return config


@pytest.fixture
def booking_data():
    """Synthetic bookings for independent pipeline testing."""

    columns = get_feature_columns(
        "regression",
        {
            "task_settings": {
                "regression": {
                    "numeric_features": [
                        "LeadTime",
                        "ArrivalDateYear",
                        "ArrivalDateWeekNumber",
                        "ArrivalDateDayOfMonth",
                        "StaysInWeekendNights",
                        "StaysInWeekNights",
                        "Adults",
                        "Children",
                        "Babies",
                        "PreviousCancellations",
                        "PreviousBookingsNotCanceled",
                    ],
                    "categorical_features": [
                        "ArrivalDateMonth",
                        "Meal",
                        "Country",
                        "MarketSegment",
                        "DistributionChannel",
                        "IsRepeatedGuest",
                        "ReservedRoomType",
                    ],
                }
            }
        },
    )

    numeric_columns = columns[:11]
    categorical_columns = columns[11:]

    data = {}

    for column in numeric_columns:
        data[column] = np.arange(24, dtype=float)

    for column in categorical_columns:
        data[column] = ["A"] * 12 + ["B"] * 12

    data["IsRepeatedGuest"] = ["0"] * 12 + ["1"] * 12

    X = pd.DataFrame(data)

    # Deliberate missing values.
    X.loc[23, "Children"] = np.nan
    X.loc[0, "Country"] = np.nan

    return X


def test_preprocessor_is_unfitted(pipeline_config):
    preprocessor = build_preprocessor(
        "regression",
        pipeline_config,
    )

    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)


@pytest.mark.parametrize(
    "task",
    ["regression", "classification", "clustering"],
)
def test_preprocessing_all_tasks(
    pipeline_config,
    booking_data,
    task,
):
    columns = get_feature_columns(
        task,
        pipeline_config,
    )

    X = booking_data[columns]

    preprocessor = build_preprocessor(
        task,
        pipeline_config,
        dense_output=True,
    )

    transformed = preprocessor.fit_transform(X)

    assert isinstance(transformed, np.ndarray)
    assert transformed.shape[0] == len(X)
    assert np.isfinite(transformed).all()


def test_sparse_output(
    pipeline_config,
    booking_data,
):
    preprocessor = build_preprocessor(
        "regression",
        pipeline_config,
        dense_output=False,
    )

    transformed = preprocessor.fit_transform(
        booking_data
    )

    assert sparse.issparse(transformed)
    assert np.isfinite(transformed.data).all()


def test_scaling_disabled(
    pipeline_config,
    booking_data,
):
    preprocessor = build_preprocessor(
        "regression",
        pipeline_config,
        scale_numeric=False,
    )

    preprocessor.fit(booking_data)

    numeric = preprocessor.named_transformers_["numeric"]

    assert "imputer" in numeric.named_steps
    assert "scaler" not in numeric.named_steps


def test_training_median_and_unknown_category(
    pipeline_config,
    booking_data,
):
    preprocessor = build_preprocessor(
        "regression",
        pipeline_config,
        dense_output=True,
    )

    preprocessor.fit(booking_data)

    numeric = preprocessor.named_transformers_["numeric"]

    imputer = numeric.named_steps["imputer"]

    numeric_columns = pipeline_config["task_settings"][
        "regression"
    ]["numeric_features"]

    children_index = numeric_columns.index("Children")

    # Median of the nonmissing training values 0 through 22.
    assert imputer.statistics_[children_index] == 11.0

    statistics_before = imputer.statistics_.copy()

    new_booking = booking_data.iloc[[0]].copy()

    new_booking["Children"] = 99999.0
    new_booking["Country"] = "UNSEEN_COUNTRY"

    result = preprocessor.transform(new_booking)

    assert result.shape[0] == 1
    assert np.isfinite(result).all()

    # Transform must not relearn training statistics.
    np.testing.assert_array_equal(
        imputer.statistics_,
        statistics_before,
    )


def test_regression_pipeline(
    pipeline_config,
    booking_data,
):
    y = np.arange(len(booking_data), dtype=float)

    pipeline = build_model_pipeline(
        "regression",
        Ridge(),
        pipeline_config,
    )

    assert list(pipeline.named_steps) == [
        "preprocess",
        "model",
    ]

    assert "model__alpha" in pipeline.get_params()

    pipeline.fit(booking_data, y)

    predictions = pipeline.predict(
        booking_data.iloc[:3]
    )

    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()


def test_classification_pipeline(
    pipeline_config,
    booking_data,
):
    y = np.array([0] * 12 + [1] * 12)

    pipeline = build_model_pipeline(
        "classification",
        LogisticRegression(max_iter=1000),
        pipeline_config,
    )

    pipeline.fit(booking_data, y)

    probabilities = pipeline.predict_proba(
        booking_data.iloc[:3]
    )

    assert probabilities.shape == (3, 2)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_optional_pca_reducer(
    pipeline_config,
    booking_data,
):
    y = np.arange(len(booking_data), dtype=float)

    pipeline = build_model_pipeline(
        "regression",
        Ridge(),
        pipeline_config,
        reducer=PCA(n_components=2),
        dense_output=True,
    )

    assert list(pipeline.named_steps) == [
        "preprocess",
        "reducer",
        "model",
    ]

    pipeline.fit(booking_data, y)

    assert pipeline.named_steps["reducer"].n_components_ == 2


def test_clustering_pipeline(
    pipeline_config,
    booking_data,
):
    columns = get_feature_columns(
        "clustering",
        pipeline_config,
    )

    X = booking_data[columns]

    pipeline = build_model_pipeline(
        "clustering",
        KMeans(
            n_clusters=2,
            random_state=42,
            n_init=10,
        ),
        pipeline_config,
        dense_output=True,
    )

    labels = pipeline.fit_predict(X)

    assert labels.shape == (len(X),)
    assert len(np.unique(labels)) == 2


def test_pipeline_serialization(
    pipeline_config,
    booking_data,
    tmp_path,
):
    y = np.arange(len(booking_data), dtype=float)

    pipeline = build_model_pipeline(
        "regression",
        Ridge(),
        pipeline_config,
    )

    pipeline.fit(booking_data, y)

    expected = pipeline.predict(booking_data)

    artifact_path = tmp_path / "test_pipeline.joblib"

    joblib.dump(pipeline, artifact_path)

    loaded_pipeline = joblib.load(artifact_path)

    actual = loaded_pipeline.predict(booking_data)

    np.testing.assert_allclose(actual, expected)
