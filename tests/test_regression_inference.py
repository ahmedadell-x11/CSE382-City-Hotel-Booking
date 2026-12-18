"""Tests for the validated regression application adapter."""

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.regression import inference
from src.app.input_validation import EXPECTED_FEATURES


EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "adr_booking_example.json"
)


@pytest.fixture
def booking():
    return json.loads(EXAMPLE.read_text(encoding="utf-8-sig"))


@pytest.fixture
def fake_model(tmp_path, monkeypatch):
    path = tmp_path / "final_pipeline.joblib"
    path.write_bytes(b"test fixture")
    metadata = {
    "task": "regression",
    "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
}
    (path.parent / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    class FakePipeline:
        def __init__(self):
            self.named_steps = {
                "preprocess": SimpleNamespace(
                    feature_names_in_=np.array(EXPECTED_FEATURES)
                ),
                "model": object(),
            }
            self.prediction_calls = 0

        def predict(self, X):
            self.prediction_calls += 1
            assert list(X.columns) == list(EXPECTED_FEATURES)
            assert X["IsRepeatedGuest"].iloc[0] == "0"
            return np.full(len(X), 119.5)

        def fit(self, *args, **kwargs):
            raise AssertionError("Inference must never retrain.")

    pipeline = FakePipeline()

    monkeypatch.setattr(
        inference.joblib, "load", lambda _: pipeline
    )

    return path, pipeline


def test_single_booking(booking, fake_model):
    path, pipeline = fake_model
    result = inference.predict_adr(booking, path)
    assert result == 119.5
    assert pipeline.prediction_calls == 1


def test_multiple_bookings(booking, fake_model):
    path, pipeline = fake_model
    result = inference.predict_adr([booking, booking.copy()], path)
    assert result == [119.5, 119.5]
    assert pipeline.prediction_calls == 1


def test_rejects_missing_fields(booking, fake_model):
    path, _ = fake_model
    del booking["Meal"]
    with pytest.raises(ValueError, match="Missing"):
        inference.predict_adr(booking, path)


def test_rejects_forbidden_extra_feature(booking, fake_model):
    path, _ = fake_model
    booking["ADR"] = 100
    with pytest.raises(ValueError, match="Unexpected"):
        inference.predict_adr(booking, path)


def test_rejects_invalid_calendar_date(booking, fake_model):
    path, _ = fake_model
    booking["ArrivalDateMonth"] = "February"
    booking["ArrivalDateDayOfMonth"] = 30
    with pytest.raises(ValueError, match="Invalid arrival date"):
        inference.predict_adr(booking, path)


def test_rejects_missing_model(booking, tmp_path):
    with pytest.raises(FileNotFoundError):
        inference.predict_adr(
            booking,
            tmp_path / "missing.joblib",
        )


def test_rejects_empty_batch(fake_model):
    path, _ = fake_model
    with pytest.raises(ValueError):
        inference.predict_adr([], path)

def test_rejects_tampered_model(booking, fake_model):
    path, _ = fake_model
    path.write_bytes(b"modified model")

    with pytest.raises(ValueError, match="checksum mismatch"):
        inference.predict_adr(booking, path)