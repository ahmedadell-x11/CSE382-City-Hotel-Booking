"""Validated ADR inference for application integration."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.app.input_validation import validate_booking
from src.utils.config import PROJECT_ROOT
from src.app.artifact_verification import verify_artifact

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "artifacts" / "regression" / "best_pipeline.joblib"
)


def predict_adr(
    booking: dict | list[dict],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float | list[float]:
    """Predict ADR for one booking or a batch, without fitting.

    A dictionary returns one float.
    A nonempty list of dictionaries returns a list of floats.
    """

    single = isinstance(booking, dict)

    if single:
        bookings = [booking]
    elif isinstance(booking, list) and booking:
        bookings = bookings_container = booking
        if not all(isinstance(item, dict) for item in bookings_container):
            raise ValueError("Every booking must be a dictionary.")
    else:
        raise ValueError(
            "Expected a booking dictionary or a nonempty list."
        )

    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Final regression model is missing: {path}"
        )

    verify_artifact(path, path.with_name("metadata.json"), "regression")
    pipeline = joblib.load(path)   

    if list(pipeline.named_steps) != ["preprocess", "model"]:
        raise ValueError("Unexpected final regression pipeline structure.")

    columns = list(
        pipeline.named_steps["preprocess"].feature_names_in_
    )

    frames = [
        validate_booking(item, columns)
        for item in bookings
    ]

    X = pd.concat(frames, ignore_index=True)

    predictions = np.asarray(
        pipeline.predict(X),
        dtype=float,
    )

    if (
        predictions.shape != (len(bookings),)
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid regression predictions.")

    values = [float(value) for value in predictions]

    return values[0] if single else values
