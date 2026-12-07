
"""Fixed task-specific feature schemas and leakage safeguards."""

from src.data.loader import SOURCE_COLUMNS


# Regression and classification share the same input schema.
SUPERVISED_NUMERIC_FEATURES = (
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
)


SUPERVISED_CATEGORICAL_FEATURES = (
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "ReservedRoomType",
)


CLUSTERING_NUMERIC_FEATURES = (
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
)


CLUSTERING_CATEGORICAL_FEATURES = (
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "ReservedRoomType",
)


# Fixed schemas from Section 5.2 of the project handbook.
FEATURE_SCHEMA = {
    "regression": {
        "numeric_features": SUPERVISED_NUMERIC_FEATURES,
        "categorical_features": SUPERVISED_CATEGORICAL_FEATURES,
    },
    "classification": {
        "numeric_features": SUPERVISED_NUMERIC_FEATURES,
        "categorical_features": SUPERVISED_CATEGORICAL_FEATURES,
    },
    "clustering": {
        "numeric_features": CLUSTERING_NUMERIC_FEATURES,
        "categorical_features": CLUSTERING_CATEGORICAL_FEATURES,
    },
}


# These columns must never be supplied as model inputs.
FORBIDDEN_FEATURES = {
    "ADR",
    "IsCanceled",
    "AssignedRoomType",
    "BookingChanges",
    "DepositType",
    "Agent",
    "Company",
    "DaysInWaitingList",
    "CustomerType",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ReservationStatus",
    "ReservationStatusDate",
    "row_id",
}


def _validate_feature_list(
    task: str,
    key: str,
    columns: list[str],
) -> None:
    """Validate one configured feature list against the contract."""

    if not isinstance(columns, list):
        raise ValueError(
            f"{task}.{key} must be a list."
        )

    if not all(isinstance(column, str) for column in columns):
        raise ValueError(
            f"{task}.{key} must contain only strings."
        )

    if len(columns) != len(set(columns)):
        raise ValueError(
            f"Duplicate features in {task}.{key}."
        )

    forbidden = set(columns) & FORBIDDEN_FEATURES

    if forbidden:
        raise ValueError(
            f"Forbidden features in {task}.{key}: "
            f"{sorted(forbidden)}"
        )

    unknown = set(columns) - set(SOURCE_COLUMNS)

    if unknown:
        raise ValueError(
            f"Unknown source features: {sorted(unknown)}"
        )

    expected = list(FEATURE_SCHEMA[task][key])

    if columns != expected:
        missing = set(expected) - set(columns)
        unexpected = set(columns) - set(expected)

        raise ValueError(
            f"Feature schema mismatch in {task}.{key}. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}. "
            f"Feature order must also match the handbook."
        )


def get_feature_columns(
    task: str,
    config: dict,
) -> list[str]:
    """Return validated features in the fixed handbook order."""

    if task not in FEATURE_SCHEMA:
        raise ValueError(f"Unknown task: {task}.")

    task_settings = config.get("task_settings", {})

    if task not in task_settings:
        raise ValueError(
            f"Task configuration is missing for {task}."
        )

    settings = task_settings[task]

    for key in (
        "numeric_features",
        "categorical_features",
    ):
        if key not in settings:
            raise ValueError(
                f"Missing feature list: {task}.{key}"
            )

        _validate_feature_list(
            task,
            key,
            settings[key],
        )

    numeric_features = settings["numeric_features"]

    categorical_features = settings["categorical_features"]

    features = numeric_features + categorical_features

    if len(features) != len(set(features)):
        raise ValueError(
            "Numerical and categorical features overlap."
        )

    return features
