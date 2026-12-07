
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
