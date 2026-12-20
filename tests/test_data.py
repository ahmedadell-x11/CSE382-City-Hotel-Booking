
"""Tests for shared configuration and data preparation."""

import pytest
import yaml

from src.utils.config import (
    _read_yaml,
    load_config,
    load_config_for_tasks,
)

from src.preprocessing.feature_schema import FEATURE_SCHEMA


@pytest.fixture
def independent_config(tmp_path):
    """Create temporary configuration with only regression settings."""

    config = _read_yaml("config.yaml")

    for task, settings in config["tasks"].items():

        settings["config"] = str(
            tmp_path / f"{task}.yaml"
        )

    regression = {
        key: list(value)
        for key, value in FEATURE_SCHEMA["regression"].items()
    }

    regression.update({
        "baseline_model": "ridge",

        "models": {
            "ridge": {"alpha": 1.0},
            "decision_tree": {"random_state": 42},
            "random_forest": {"random_state": 42},
        },

        "search_spaces": {
            "ridge": {"alpha": [0.1, 1.0]},
            "decision_tree": {"max_depth": [3, 5]},
            "random_forest": {"n_estimators": [50, 100]},
        },
    })

    regression_path = tmp_path / "regression.yaml"

    regression_path.write_text(
        yaml.safe_dump(regression),
        encoding="utf-8",
    )

    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    return str(config_path)


def test_base_configuration_only(independent_config):

    config = load_config_for_tasks(
        [],
        independent_config,
    )

    assert config["project"]["random_state"] == 42

    assert config["task_settings"] == {}


def test_independent_task_loading(independent_config):

    config = load_config_for_tasks(
        ["regression"],
        independent_config,
    )

    assert set(config["task_settings"]) == {
        "regression"
    }

    assert config["task_settings"]["regression"][
        "baseline_model"
    ] == "ridge"


def test_full_configuration_remains_strict(independent_config):

    with pytest.raises(FileNotFoundError):

        load_config(independent_config)


def test_missing_requested_task(independent_config):

    with pytest.raises(FileNotFoundError):

        load_config_for_tasks(
            ["classification"],
            independent_config,
        )


def test_unknown_requested_task(independent_config):

    with pytest.raises(
        ValueError,
        match="Unknown requested tasks",
    ):

        load_config_for_tasks(
            ["invalid_task"],
            independent_config,
        )


def test_duplicate_requested_tasks(independent_config):

    with pytest.raises(
        ValueError,
        match="Duplicate requested tasks",
    ):

        load_config_for_tasks(
            ["regression", "regression"],
            independent_config,
        )


# Additional configuration, loader and cleaning tests.

import hashlib

import numpy as np
import pandas as pd

from src.data.loader import load_data
from src.data.cleaning import clean_data


@pytest.fixture
def synthetic_hotel_data(tmp_path):
    """Create an isolated dataset matching the H2 source schema."""

    config = load_config_for_tasks([])

    booking = {
        "IsCanceled": 0,
        "LeadTime": 45,
        "ArrivalDateYear": 2017,
        "ArrivalDateMonth": "August",
        "ArrivalDateWeekNumber": 32,
        "ArrivalDateDayOfMonth": 10,
        "StaysInWeekendNights": 2,
        "StaysInWeekNights": 3,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 1,
        "ReservedRoomType": "A",
        "AssignedRoomType": "A",
        "BookingChanges": 0,
        "DepositType": "No Deposit",
        "Agent": 9,
        "Company": None,
        "DaysInWaitingList": 0,
        "CustomerType": "Transient",
        "ADR": 100.0,
        "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
        "ReservationStatus": "Check-Out",
        "ReservationStatusDate": "2017-08-15",
    }

    # Row 1 is an exact duplicate of row 0.
    duplicate = dict(booking)

    second_booking = dict(booking)

    second_booking.update({
        "LeadTime": 80,
        "ADR": 150.0,
        "IsCanceled": 1,
        "Country": " NULL ",
        "Children": None,
        "ReservationStatus": "Canceled",
    })

    third_booking = dict(booking)

    third_booking.update({
        "LeadTime": 10,
        "ADR": 90.0,
        "IsRepeatedGuest": 1,
    })

    frame = pd.DataFrame([
        booking,
        duplicate,
        second_booking,
        third_booking,
    ])

    path = tmp_path / "H2.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )

    config["data"]["path"] = str(path)

    config["data"]["expected_rows"] = 4

    config["data"]["expected_columns"] = 31

    return frame, config, path


def test_loader_schema_and_checksum(synthetic_hotel_data):

    original, config, path = synthetic_hotel_data

    loaded = load_data(config)

    assert loaded.shape == (4, 32)

    assert set(loaded.columns) == (
        set(original.columns) | {"row_id"}
    )

    assert loaded["row_id"].tolist() == [0, 1, 2, 3]

    expected_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert loaded.attrs["dataset_sha256"] == expected_hash

    assert loaded.attrs["raw_row_count"] == 4

    assert loaded.attrs["source_column_count"] == 31


def test_loader_missing_values_and_types(
    synthetic_hotel_data,
):

    _, config, _ = synthetic_hotel_data

    loaded = load_data(config)

    assert pd.isna(
        loaded.loc[2, "Country"]
    )

    assert pd.isna(
        loaded.loc[2, "Children"]
    )

    assert loaded["Company"].isna().all()

    assert loaded["IsRepeatedGuest"].tolist() == [
        "0", "0", "0", "1"
    ]

    assert pd.api.types.is_numeric_dtype(
        loaded["ADR"]
    )


def test_loader_wrong_row_count(synthetic_hotel_data):

    _, config, _ = synthetic_hotel_data

    config["data"]["expected_rows"] = 5

    with pytest.raises(ValueError):
        load_data(config)


def test_loader_wrong_source_schema(
    synthetic_hotel_data,
):

    original, config, path = synthetic_hotel_data

    incorrect = original.rename(
        columns={"LeadTime": "IncorrectColumn"}
    )

    incorrect.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_data(config)


def test_cleaning_removes_exact_duplicates(
    synthetic_hotel_data,
):

    _, config, _ = synthetic_hotel_data

    loaded = load_data(config)

    first = clean_data(loaded, config)

    second = clean_data(loaded, config)

    assert len(first) == 3

    assert first["row_id"].tolist() == [0, 2, 3]

    assert first.attrs["duplicate_count"] == 1

    assert first.attrs["retained_row_count"] == 3

    assert first.attrs["cleaning_policy"] == (
        "deterministic_v1_drop_exact"
    )

    pd.testing.assert_frame_equal(first, second)

    # Cleaning must not modify the original DataFrame.
    assert len(loaded) == 4

    assert first.attrs["dataset_sha256"] == (
        loaded.attrs["dataset_sha256"]
    )


def test_cleaning_invalid_counts(
    synthetic_hotel_data,
):

    _, config, _ = synthetic_hotel_data

    loaded = load_data(config)

    loaded["Adults"] = loaded["Adults"].astype(float)

    loaded.loc[3, "Adults"] = -1

    loaded.loc[3, "Children"] = 1.5

    cleaned = clean_data(loaded, config)

    indexed = cleaned.set_index("row_id")

    assert pd.isna(indexed.loc[3, "Adults"])

    assert pd.isna(indexed.loc[3, "Children"])

    # Missing counts must not be imputed during cleaning.
    assert pd.isna(indexed.loc[2, "Children"])


@pytest.mark.parametrize(
    "column, value",
    [
        ("ADR", np.nan),
        ("IsCanceled", 2),
    ],
)
def test_cleaning_invalid_targets_rejected(
    synthetic_hotel_data,
    column,
    value,
):

    _, config, _ = synthetic_hotel_data

    loaded = load_data(config)

    loaded.loc[3, column] = value

    with pytest.raises(ValueError):
        clean_data(loaded, config)


@pytest.mark.parametrize(
    "tasks",
    [
        "regression",
        [123],
    ],
)
def test_invalid_task_request_type(
    independent_config,
    tasks,
):

    with pytest.raises(ValueError):
        load_config_for_tasks(
            tasks,
            independent_config,
        )


def test_invalid_task_configuration(
    independent_config,
):

    from pathlib import Path

    config_path = Path(independent_config)

    regression_path = (
        config_path.parent / "regression.yaml"
    )

    regression_path.write_text(
        yaml.safe_dump(["invalid", "configuration"]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_config_for_tasks(
            ["regression"],
            independent_config,
        )
