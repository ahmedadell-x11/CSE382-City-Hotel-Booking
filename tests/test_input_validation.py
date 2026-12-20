
"""Automated tests for shared booking input validation."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.app.input_validation import validate_booking

from src.preprocessing.feature_schema import (
    SUPERVISED_NUMERIC_FEATURES,
    SUPERVISED_CATEGORICAL_FEATURES,
)


@pytest.fixture
def feature_columns():
    """Expected raw supervised input schema."""

    return list(
        SUPERVISED_NUMERIC_FEATURES
        + SUPERVISED_CATEGORICAL_FEATURES
    )


@pytest.fixture
def valid_booking():
    """Synthetic valid booking containing all required fields."""

    return {
        "LeadTime": 45,
        "ArrivalDateYear": 2017,
        "ArrivalDateWeekNumber": 32,
        "ArrivalDateDayOfMonth": 10,
        "StaysInWeekendNights": 2,
        "StaysInWeekNights": 3,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 1,
        "ArrivalDateMonth": "August",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": "0",
        "ReservedRoomType": "A",
    }


def test_valid_booking(
    valid_booking,
    feature_columns,
):
    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert isinstance(frame, pd.DataFrame)

    assert frame.shape == (1, 18)

    assert frame.columns.tolist() == feature_columns

    assert frame.loc[0, "Adults"] == 2

    assert frame.loc[0, "Meal"] == "BB"

    assert frame.loc[0, "IsRepeatedGuest"] == "0"


def test_metadata_feature_order(
    valid_booking,
    feature_columns,
):
    reversed_columns = feature_columns[::-1]

    frame = validate_booking(
        valid_booking,
        reversed_columns,
    )

    assert frame.columns.tolist() == reversed_columns


def test_input_dictionary_order(
    valid_booking,
    feature_columns,
):
    reversed_booking = dict(
        reversed(list(valid_booking.items()))
    )

    frame = validate_booking(
        reversed_booking,
        feature_columns,
    )

    assert frame.columns.tolist() == feature_columns


def test_original_booking_unchanged(
    valid_booking,
    feature_columns,
):
    original = deepcopy(valid_booking)

    validate_booking(
        valid_booking,
        feature_columns,
    )

    assert valid_booking == original


def test_missing_values_allowed(
    valid_booking,
    feature_columns,
):
    valid_booking["Children"] = None

    valid_booking["Country"] = None

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert pd.isna(frame.loc[0, "Children"])

    assert pd.isna(frame.loc[0, "Country"])


def test_all_null_fields(
    feature_columns,
):
    booking = {
        column: None
        for column in feature_columns
    }

    frame = validate_booking(
        booking,
        feature_columns,
    )

    assert frame.shape == (1, 18)

    assert frame.isna().all().all()


def test_category_normalization(
    valid_booking,
    feature_columns,
):
    valid_booking["Meal"] = " BB "

    valid_booking["Country"] = " NULL "

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert frame.loc[0, "Meal"] == "BB"

    assert pd.isna(frame.loc[0, "Country"])


def test_unseen_categories_allowed(
    valid_booking,
    feature_columns,
):
    valid_booking["Country"] = "NEW_COUNTRY"

    valid_booking["Meal"] = "NEW_MEAL"

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert frame.loc[0, "Country"] == "NEW_COUNTRY"

    assert frame.loc[0, "Meal"] == "NEW_MEAL"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (1, "1"),
        (1.0, "1"),
        (" 0 ", "0"),
    ],
)
def test_binary_guest_normalization(
    valid_booking,
    feature_columns,
    value,
    expected,
):
    valid_booking["IsRepeatedGuest"] = value

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert frame.loc[0, "IsRepeatedGuest"] == expected


def test_missing_field_rejected(
    valid_booking,
    feature_columns,
):
    del valid_booking["Children"]

    with pytest.raises(
        ValueError,
        match="Missing",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


@pytest.mark.parametrize(
    "field",
    [
        "ADR",
        "IsCanceled",
        "row_id",
    ],
)
def test_extra_fields_rejected(
    valid_booking,
    feature_columns,
    field,
):
    valid_booking[field] = 1

    with pytest.raises(
        ValueError,
        match="Unexpected",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


@pytest.mark.parametrize(
    "column, value",
    [
        ("Adults", -1),
        ("Children", 1.5),
        ("LeadTime", "invalid"),
        ("Adults", "2"),
        ("Babies", True),
        ("LeadTime", np.inf),
        ("LeadTime", -np.inf),
        ("Children", np.nan),
        ("ArrivalDateYear", 0),
        ("ArrivalDateWeekNumber", 54),
        ("ArrivalDateDayOfMonth", 32),
    ],
)
def test_invalid_numeric_values(
    valid_booking,
    feature_columns,
    column,
    value,
):
    valid_booking[column] = value

    with pytest.raises(
        ValueError,
        match=column,
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


@pytest.mark.parametrize(
    "column, value",
    [
        ("IsRepeatedGuest", 2),
        ("IsRepeatedGuest", "yes"),
        ("Meal", ["BB", "HB"]),
        ("Country", {"country": "PRT"}),
        ("ArrivalDateMonth", "NotAMonth"),
    ],
)
def test_invalid_categories(
    valid_booking,
    feature_columns,
    column,
    value,
):
    valid_booking[column] = value

    with pytest.raises(
        ValueError,
        match=column,
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


@pytest.mark.parametrize(
    "year, month, day",
    [
        (2017, "February", 29),
        (2017, "February", 30),
        (2017, "April", 31),
    ],
)
def test_invalid_calendar_date(
    valid_booking,
    feature_columns,
    year,
    month,
    day,
):
    valid_booking.update({
        "ArrivalDateYear": year,
        "ArrivalDateMonth": month,
        "ArrivalDateDayOfMonth": day,
    })

    with pytest.raises(
        ValueError,
        match="Invalid arrival date",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


def test_valid_leap_year(
    valid_booking,
    feature_columns,
):
    valid_booking.update({
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "February",
        "ArrivalDateDayOfMonth": 29,
    })

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert frame.loc[0, "ArrivalDateDayOfMonth"] == 29


def test_unknown_year_february_29(
    valid_booking,
    feature_columns,
):
    valid_booking.update({
        "ArrivalDateYear": None,
        "ArrivalDateMonth": "February",
        "ArrivalDateDayOfMonth": 29,
    })

    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    assert pd.isna(
        frame.loc[0, "ArrivalDateYear"]
    )


def test_duplicate_metadata_feature(
    valid_booking,
    feature_columns,
):
    feature_columns.append("Adults")

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


def test_forbidden_metadata_feature(
    valid_booking,
    feature_columns,
):
    feature_columns.append("ADR")

    with pytest.raises(
        ValueError,
        match="Invalid metadata",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


def test_incomplete_metadata_schema(
    valid_booking,
    feature_columns,
):
    feature_columns.remove("Adults")

    with pytest.raises(
        ValueError,
        match="Invalid metadata",
    ):
        validate_booking(
            valid_booking,
            feature_columns,
        )


def test_invalid_booking_type(
    feature_columns,
):
    with pytest.raises(
        ValueError,
        match="dictionary",
    ):
        validate_booking(
            [],
            feature_columns,
        )


def test_output_data_types(
    valid_booking,
    feature_columns,
):
    frame = validate_booking(
        valid_booking,
        feature_columns,
    )

    for column in SUPERVISED_NUMERIC_FEATURES:

        assert pd.api.types.is_numeric_dtype(
            frame[column]
        )

    for column in SUPERVISED_CATEGORICAL_FEATURES:

        assert pd.api.types.is_object_dtype(
            frame[column]
        )
