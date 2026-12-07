
"""Deterministic cleaning of the City Hotel H2 dataset."""

import numpy as np
import pandas as pd

from src.data.loader import SOURCE_COLUMNS


# These variables represent nonnegative integer counts.
COUNT_COLUMNS = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]


def _validate_input(df: pd.DataFrame) -> None:
    """Validate the structure of the loaded dataset."""

    required_columns = set(SOURCE_COLUMNS) | {"row_id"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("The dataset is empty.")

    if df["row_id"].isna().any():
        raise ValueError("Row identifiers cannot be missing.")

    if not df["row_id"].is_unique:
        raise ValueError("Row identifiers must be unique.")

    if not pd.api.types.is_integer_dtype(df["row_id"]):
        raise ValueError("Row identifiers must be integers.")

    if (df["row_id"] < 0).any():
        raise ValueError("Row identifiers cannot be negative.")


def _validate_targets(df: pd.DataFrame) -> None:
    """Require valid regression and classification targets."""

    adr = df["ADR"]

    if adr.isna().any():
        raise ValueError("ADR contains missing target values.")

    if not np.isfinite(adr.to_numpy(dtype=float)).all():
        raise ValueError("ADR contains nonfinite target values.")

    canceled = df["IsCanceled"]

    if not canceled.isin([0, 1]).all():
        raise ValueError(
            "IsCanceled must contain only 0 and 1."
        )


def _remove_duplicates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Remove exact source duplicates, keeping the lowest row ID."""

    original_count = len(df)

    # Sorting guarantees that the lowest original ID is retained.
    df = df.sort_values("row_id")

    df = df.drop_duplicates(
        subset=SOURCE_COLUMNS,
        keep="first",
    ).copy()

    duplicate_count = original_count - len(df)

    return df, duplicate_count


def _clean_invalid_counts(
    df: pd.DataFrame,
) -> dict:
    """Replace invalid nonnegative count values with NaN."""

    invalid_counts = {}

    for column in COUNT_COLUMNS:
        values = df[column].astype(float)

        finite = np.isfinite(values)

        # Negative, infinite and fractional counts are invalid.
        invalid_mask = values.notna() & (
            ~finite
            | (values < 0)
            | (values != np.floor(values))
        )

        invalid_counts[column] = int(invalid_mask.sum())

        df.loc[invalid_mask, column] = np.nan

    return invalid_counts


def clean_data(
    df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Return deterministically cleaned data with stable row IDs."""

    if config["split"]["duplicate_policy"] != "drop_exact":
        raise ValueError("Unsupported duplicate policy.")

    _validate_input(df)

    _validate_targets(df)

    # Avoid modifying the original DataFrame.
    cleaned = df.copy()

    # Preserve source metadata supplied by loader.py.
    metadata = dict(df.attrs)

    raw_row_count = len(cleaned)

    # Source values have already been normalized by loader.py.
    cleaned, duplicate_count = _remove_duplicates(cleaned)

    invalid_counts = _clean_invalid_counts(cleaned)

    # Negative ADR values are flagged, not removed or clipped.
    negative_adr_count = int(
        (cleaned["ADR"] < 0).sum()
    )

    # Classification target remains an integer.
    cleaned["IsCanceled"] = cleaned["IsCanceled"].astype(int)

    # Reset the pandas index without changing original row IDs.
    cleaned = cleaned.reset_index(drop=True)

    # Preserve metadata and record the cleaning results.
    cleaned.attrs.update(metadata)

    cleaned.attrs["raw_row_count"] = raw_row_count
    cleaned.attrs["duplicate_count"] = duplicate_count
    cleaned.attrs["retained_row_count"] = len(cleaned)
    cleaned.attrs["invalid_counts"] = invalid_counts
    cleaned.attrs["negative_adr_count"] = negative_adr_count

    cleaned.attrs["cleaning_policy"] = (
        "deterministic_v1_drop_exact"
    )

    return cleaned
