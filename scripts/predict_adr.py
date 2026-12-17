"""Predict ADR for new hotel bookings using the saved regression model."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL = (
    PROJECT_ROOT
    / "artifacts"
    / "regression"
    / "final_pipeline.joblib"
)

NUMERIC_COLUMNS = (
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


def predict_adr(booking_path: Path, model_path: Path = DEFAULT_MODEL):
    """Load a fitted pipeline and predict one or more bookings."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved regression model not found: {model_path}"
        )

    with booking_path.open(encoding="utf-8-sig") as file:
        bookings = json.load(file)

    if isinstance(bookings, dict):
        bookings = [bookings]

    if not isinstance(bookings, list) or not bookings:
        raise ValueError("Expected a booking object or nonempty list.")

    if not all(isinstance(row, dict) for row in bookings):
        raise ValueError("Each booking must be a JSON object.")

    pipeline = joblib.load(model_path)

    expected_columns = list(
        pipeline.named_steps["preprocess"].feature_names_in_
    )

    numeric = set(NUMERIC_COLUMNS)

    for index, booking in enumerate(bookings, start=1):
        missing = set(expected_columns) - set(booking)
        extra = set(booking) - set(expected_columns)

        if missing or extra:
            raise ValueError(
                f"Booking {index}: missing={sorted(missing)}, "
                f"unexpected={sorted(extra)}"
            )

    X = pd.DataFrame(bookings, columns=expected_columns)

    for column in expected_columns:
        if column in numeric:
            X[column] = pd.to_numeric(X[column], errors="raise")
        else:
            X[column] = X[column].astype("object")

    predictions = np.asarray(pipeline.predict(X), dtype=float)

    if not np.isfinite(predictions).all():
        raise ValueError("Model returned nonfinite predictions.")

    return predictions.tolist()


def main():
    parser = argparse.ArgumentParser(
        description="Predict hotel ADR without retraining."
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="JSON file containing one booking or a list of bookings.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Saved final regression pipeline.",
    )

    args = parser.parse_args()

    predictions = predict_adr(args.input, args.model)

    print(json.dumps({
        "model": "final_regression_pipeline",
        "booking_count": len(predictions),
        "predicted_adr": predictions,
    }, indent=2))


if __name__ == "__main__":
    main()
