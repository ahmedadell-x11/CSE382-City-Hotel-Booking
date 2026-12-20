"""Load-only inference for saved City Hotel cancellation classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.app.input_validation import validate_booking
from src.classification.models import MODEL_CLASSES
from src.utils.config import PROJECT_ROOT
from src.app.artifact_verification import verify_artifact

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "artifacts" / "classification" / "best_pipeline.joblib"
)
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "artifacts" / "classification" / "metadata.json"
)


def predict_cancellation(
    booking: dict | list[dict],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> dict | list[dict]:
    """Return cancellation class and class-1 probability without fitting.

    One booking returns one dictionary. A nonempty list returns a list of
    dictionaries in the same order. The configured decision threshold is used
    to turn probability into the predicted class.
    """

    single = isinstance(booking, dict)
    if single:
        bookings = [booking]
    elif isinstance(booking, list) and booking and all(
        isinstance(item, dict) for item in booking
    ):
        bookings = booking
    else:
        raise ValueError("Expected a booking dictionary or a nonempty list of dictionaries.")

    model_file = Path(model_path)
    metadata_file = Path(metadata_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Final classification model is missing: {model_file}")
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Classification metadata is missing: {metadata_file}")

    metadata = verify_artifact(model_file, metadata_file, "classification")
    
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != 1
        or metadata.get("task") != "classification"
        or metadata.get("target") != "IsCanceled"
        or metadata.get("classes") != [0, 1]
    ):
        raise ValueError("Invalid classification artifact metadata.")

    threshold = metadata.get("decision_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid classification decision threshold.")

    columns = metadata.get("feature_columns")
    if not isinstance(columns, list) or not columns or not all(
        isinstance(column, str) for column in columns
    ):
        raise ValueError("Invalid classification feature schema in metadata.")

    frames = [validate_booking(item, columns) for item in bookings]
    X = pd.concat(frames, ignore_index=True)
    pipeline = joblib.load(model_file)

    if list(pipeline.named_steps) != ["preprocess", "model"]:
        raise ValueError("Unexpected final classification pipeline structure.")

    selected = metadata.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("Missing selected-model metadata.")

    model_name = selected.get("model")
    if model_name not in MODEL_CLASSES:
        raise ValueError("Unsupported selected model in metadata.")
    if selected.get("configuration") not in {"baseline", "tuned"}:
        raise ValueError("Invalid selected configuration in metadata.")
    if selected.get("representation") != "original":
        raise ValueError("Unsupported selected representation in metadata.")

    estimator = pipeline.named_steps["model"]
    expected_estimator = MODEL_CLASSES[model_name]
    if type(estimator) is not expected_estimator:
        raise ValueError(
            "Loaded classifier identity differs from selected metadata."
        )

    selected_parameters = selected.get("params")
    if not isinstance(selected_parameters, dict):
        raise ValueError("Invalid selected parameters in metadata.")
    actual_parameters = estimator.get_params(deep=False)
    unsupported_parameters = set(selected_parameters) - set(actual_parameters)
    if unsupported_parameters:
        raise ValueError(
            "Selected metadata contains unsupported parameters: "
            f"{sorted(unsupported_parameters)}"
        )
    mismatched_parameters = {
        name: (expected, actual_parameters[name])
        for name, expected in selected_parameters.items()
        if actual_parameters[name] != expected
    }
    if mismatched_parameters:
        raise ValueError(
            "Loaded classifier parameters differ from selected metadata: "
            f"{mismatched_parameters}"
        )

    fitted_columns = list(pipeline.named_steps["preprocess"].feature_names_in_)
    if fitted_columns != columns:
        raise ValueError("Classifier feature schema differs from metadata.")
    classes = list(pipeline.named_steps["model"].classes_)
    if classes != [0, 1]:
        raise ValueError("Expected classifier classes [0, 1].")

    probabilities = np.asarray(pipeline.predict_proba(X), dtype=float)
    if (
        probabilities.shape != (len(bookings), 2)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Classifier returned invalid probabilities.")

    results = [
        {
            "prediction": int(probability >= threshold),
            "cancellation_probability": float(probability),
        }
        for probability in probabilities[:, classes.index(1)]
    ]
    return results[0] if single else results
