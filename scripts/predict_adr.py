"""JSON command-line interface for validated ADR prediction."""

import argparse
import json
from pathlib import Path

from src.regression.inference import (
    DEFAULT_MODEL_PATH,
    predict_adr as predict_validated_adr,
)


def predict_adr(
    booking_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[float]:
    """Predict ADR from one booking or a batch of JSON bookings."""

    with Path(booking_path).open(
        encoding="utf-8-sig"
    ) as file:
        bookings = json.load(file)

    if isinstance(bookings, dict):
        result = predict_validated_adr(bookings, model_path)
        return [float(result)]

    if not isinstance(bookings, list) or not bookings:
        raise ValueError(
            "Expected a booking object or nonempty list."
        )

    result = predict_validated_adr(bookings, model_path)
    return [float(value) for value in result]


def main():
    parser = argparse.ArgumentParser(
        description="Predict hotel ADR without retraining."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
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
