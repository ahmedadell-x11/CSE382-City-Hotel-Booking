
"""Load and validate the original City Hotel H2 dataset."""

import csv
import hashlib
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import PROJECT_ROOT


# Exact source labels from the project specification.
SOURCE_COLUMNS = [
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "Agent",
    "Company",
    "DaysInWaitingList",
    "CustomerType",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ReservationStatus",
    "ReservationStatusDate",
]


NUMERIC_COLUMNS = [
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]


CATEGORICAL_COLUMNS = [
    column
    for column in SOURCE_COLUMNS
    if column not in NUMERIC_COLUMNS
    and column != "ReservationStatusDate"
]


MISSING_TOKENS = {"", "null", "nan", "none", "na", "n/a"}


def _validate_columns(columns: list[str]) -> None:
    """Verify that all expected source columns exist exactly once."""

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate column names detected.")

    missing = set(SOURCE_COLUMNS) - set(columns)
    unexpected = set(columns) - set(SOURCE_COLUMNS)

    if missing or unexpected:
        raise ValueError(
            f"Invalid dataset schema. "
            f"Missing columns: {sorted(missing)}. "
            f"Unexpected columns: {sorted(unexpected)}."
        )


def _normalize_text(series: pd.Series) -> pd.Series:
    """Trim whitespace and normalize missing tokens."""

    series = series.str.strip()

    missing_mask = series.str.lower().isin(MISSING_TOKENS)

    return series.mask(missing_mask, np.nan)


def load_data(config: dict) -> pd.DataFrame:
    """Load H2.csv, verify its schema and assign stable row IDs."""

    data_config = config["data"]

    if data_config["dataset"] != "H2":
        raise ValueError("Only the City Hotel H2 dataset is supported.")

    file_path = PROJECT_ROOT / data_config["path"]

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Read the original bytes and calculate their checksum.
    raw_bytes = file_path.read_bytes()

    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    csv_text = raw_bytes.decode("utf-8-sig")

    # Validate the original CSV header before pandas reads it.
    reader = csv.reader(StringIO(csv_text))

    columns = next(reader, [])

    _validate_columns(columns)

    # Read source values as strings before explicit conversion.
    df = pd.read_csv(
        StringIO(csv_text),
        dtype=str,
        keep_default_na=False,
    )

    expected_shape = (
        data_config["expected_rows"],
        data_config["expected_columns"],
    )

    if df.shape != expected_shape:
        raise ValueError(
            f"Invalid dataset dimensions. "
            f"Expected {expected_shape}, received {df.shape}."
        )

    # Preserve the canonical source column order.
    df = df[SOURCE_COLUMNS].copy()

    # Assign stable identifiers before any records are removed.
    df["row_id"] = np.arange(len(df), dtype=np.int64)

    # Normalize and strictly convert numerical fields.
    for column in NUMERIC_COLUMNS:
        values = _normalize_text(df[column])

        try:
            df[column] = pd.to_numeric(
                values,
                errors="raise",
            )

        except ValueError as error:
            raise ValueError(
                f"Invalid numeric value in column {column}."
            ) from error

    # Preserve categorical values and IDs as strings.
    for column in CATEGORICAL_COLUMNS:
        df[column] = _normalize_text(df[column])

    # Preserve the original date representation.
    df["ReservationStatusDate"] = _normalize_text(
        df["ReservationStatusDate"]
    )

    # Preserve dataset metadata for reproducibility.
    df.attrs["dataset_sha256"] = dataset_sha256
    df.attrs["raw_row_count"] = len(df)
    df.attrs["source_column_count"] = len(SOURCE_COLUMNS)

    return df
