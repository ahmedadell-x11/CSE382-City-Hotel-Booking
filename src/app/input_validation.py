
"""Validate raw booking inputs before supervised model inference."""

import calendar
import math

from numbers import Real

import numpy as np
import pandas as pd

from src.data.loader import MISSING_TOKENS

from src.preprocessing.feature_schema import (
    SUPERVISED_NUMERIC_FEATURES,
    SUPERVISED_CATEGORICAL_FEATURES,
)


EXPECTED_FEATURES = (
    SUPERVISED_NUMERIC_FEATURES
    + SUPERVISED_CATEGORICAL_FEATURES
)


MONTH_NUMBERS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}


CALENDAR_RANGES = {
    "ArrivalDateYear": (1, 9999),
    "ArrivalDateWeekNumber": (1, 53),
    "ArrivalDateDayOfMonth": (1, 31),
}


def _validate_feature_columns(
    feature_columns: list[str],
) -> None:
    """Validate the raw feature schema supplied by model metadata."""

    if not isinstance(feature_columns, list):
        raise ValueError(
            "feature_columns must be a list."
        )

    if not all(
        isinstance(column, str)
        for column in feature_columns
    ):
        raise ValueError(
            "Feature names must be strings."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Duplicate feature names in model metadata."
        )

    expected = set(EXPECTED_FEATURES)

    supplied = set(feature_columns)

    missing = expected - supplied

    unexpected = supplied - expected

    if missing or unexpected:
        raise ValueError(
            "Invalid metadata feature schema. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )


def _validate_booking_keys(
    booking: dict,
    feature_columns: list[str],
) -> None:
    """Require every expected raw field and reject extra fields."""

    if not isinstance(booking, dict):
        raise ValueError(
            "Booking input must be a dictionary."
        )

    if not all(
        isinstance(key, str)
        for key in booking
    ):
        raise ValueError(
            "Booking keys must be strings."
        )

    expected = set(feature_columns)

    supplied = set(booking)

    missing = expected - supplied

    unexpected = supplied - expected

    if missing or unexpected:
        raise ValueError(
            "Invalid booking fields. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )


def _validate_numeric(column: str, value):
    """Validate one numerical feature without imputing it."""

    if value is None:
        return np.nan

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{column} must be a number, not a boolean."
        )

    if not isinstance(value, Real):
        raise ValueError(
            f"{column} must be numeric or null."
        )

    try:
        number = float(value)

    except (ValueError, OverflowError) as error:
        raise ValueError(
            f"{column} contains an invalid number."
        ) from error

    if not math.isfinite(number):
        raise ValueError(
            f"{column} must be finite."
        )

    if not number.is_integer():
        raise ValueError(
            f"{column} must be an integer."
        )

    if column in CALENDAR_RANGES:

        minimum, maximum = CALENDAR_RANGES[column]

        if not minimum <= number <= maximum:
            raise ValueError(
                f"{column} must be between "
                f"{minimum} and {maximum}."
            )

    elif number < 0:
        raise ValueError(
            f"{column} cannot be negative."
        )

    return number


def _validate_category(column: str, value):
    """Normalize categorical values consistently with the loader."""

    if value is None:
        return np.nan

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{column} cannot be a boolean."
        )

    # Mixed scalar category types are normalized to strings.
    if isinstance(value, Real):

        try:
            number = float(value)

        except (ValueError, OverflowError) as error:
            raise ValueError(
                f"{column} contains an invalid value."
            ) from error

        if not math.isfinite(number):
            raise ValueError(
                f"{column} must contain a finite value."
            )

        if column == "IsRepeatedGuest":

            if number not in (0.0, 1.0):
                raise ValueError(
                    "IsRepeatedGuest must be 0 or 1."
                )

            value = str(int(number))

        else:
            value = str(value)

    elif not isinstance(value, str):
        raise ValueError(
            f"{column} must be a scalar category or null."
        )

    normalized = value.strip()

    # Use the same missing tokens as the dataset loader.
    if normalized.lower() in MISSING_TOKENS:
        return np.nan

    if column == "IsRepeatedGuest":

        if normalized not in {"0", "1"}:
            raise ValueError(
                "IsRepeatedGuest must be 0 or 1."
            )

    if column == "ArrivalDateMonth":

        if normalized not in MONTH_NUMBERS:
            raise ValueError(
                "ArrivalDateMonth must be a valid month name."
            )

    # Other unseen categories are allowed.
    return normalized


def _validate_calendar(values: dict) -> None:
    """Reject impossible combinations of year, month and day."""

    year = values["ArrivalDateYear"]

    month = values["ArrivalDateMonth"]

    day = values["ArrivalDateDayOfMonth"]

    # A complete date cannot be checked if month or day is missing.
    if pd.isna(month) or pd.isna(day):
        return

    # If year is missing, use a leap year for the range check.
    # This allows February 29 when the actual year is unknown.
    calendar_year = 2000 if pd.isna(year) else int(year)

    month_number = MONTH_NUMBERS[month]

    maximum_day = calendar.monthrange(
        calendar_year,
        month_number,
    )[1]

    if int(day) > maximum_day:
        raise ValueError(
            "Invalid arrival date: "
            f"{month} cannot have day {int(day)} "
            "for the supplied year."
        )


def validate_booking(
    booking: dict,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Return a validated one-row raw booking DataFrame."""

    _validate_feature_columns(feature_columns)

    _validate_booking_keys(
        booking,
        feature_columns,
    )

    validated = {}

    numeric_features = set(
        SUPERVISED_NUMERIC_FEATURES
    )

    for column in feature_columns:

        value = booking[column]

        if column in numeric_features:

            validated[column] = _validate_numeric(
                column,
                value,
            )

        else:

            validated[column] = _validate_category(
                column,
                value,
            )

    _validate_calendar(validated)

    # Preserve the exact raw feature order from metadata.
    frame = pd.DataFrame(
        [validated],
        columns=feature_columns,
    )

    # Ensure stable numerical and categorical dtypes.
    for column in SUPERVISED_NUMERIC_FEATURES:
        frame[column] = frame[column].astype(float)

    for column in SUPERVISED_CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object)

    return frame
