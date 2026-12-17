"""Tests for regression prediction without model retraining."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import predict_adr as cli


COLUMNS = ("LeadTime", "Meal")


class FakePipeline:
    def __init__(self):
        self.named_steps = {
            "preprocess": SimpleNamespace(
                feature_names_in_=np.array(COLUMNS)
            )
        }
        self.prediction_calls = 0

    def predict(self, X):
        self.prediction_calls += 1
        return np.asarray(X["LeadTime"], dtype=float) + 50.0


@pytest.fixture
def setup_predictor(tmp_path, monkeypatch):
    model = tmp_path / "model.joblib"
    model.write_bytes(b"synthetic fixture")

    pipeline = FakePipeline()

    monkeypatch.setattr(
        cli.joblib,
        "load",
        lambda path: pipeline,
    )

    def save_input(content, *, bom=False):
        path = tmp_path / "booking.json"
        path.write_text(
            json.dumps(content),
            encoding="utf-8-sig" if bom else "utf-8",
        )
        return path

    return model, pipeline, save_input


def test_predict_single_booking(setup_predictor):
    model, pipeline, save = setup_predictor

    path = save({"LeadTime": 45, "Meal": "BB"})

    assert cli.predict_adr(path, model) == [95.0]
    assert pipeline.prediction_calls == 1


def test_predict_multiple_bookings(setup_predictor):
    model, _, save = setup_predictor

    path = save([
        {"LeadTime": 10, "Meal": "BB"},
        {"LeadTime": 20, "Meal": "HB"},
    ])

    assert cli.predict_adr(path, model) == [60.0, 70.0]


def test_predict_accepts_utf8_bom(setup_predictor):
    model, _, save = setup_predictor

    path = save(
        {"LeadTime": 45, "Meal": "BB"},
        bom=True,
    )

    assert cli.predict_adr(path, model) == [95.0]


@pytest.mark.parametrize("booking", [
    {"LeadTime": 45},
    {"LeadTime": 45, "Meal": "BB", "Unexpected": 1},
])
def test_rejects_wrong_booking_schema(setup_predictor, booking):
    model, _, save = setup_predictor

    with pytest.raises(ValueError):
        cli.predict_adr(save(booking), model)


def test_rejects_invalid_numeric_input(setup_predictor):
    model, _, save = setup_predictor

    with pytest.raises(ValueError):
        cli.predict_adr(
            save({"LeadTime": "not-a-number", "Meal": "BB"}),
            model,
        )


def test_rejects_missing_model(setup_predictor, tmp_path):
    _, _, save = setup_predictor

    with pytest.raises(FileNotFoundError):
        cli.predict_adr(
            save({"LeadTime": 45, "Meal": "BB"}),
            tmp_path / "missing.joblib",
        )
