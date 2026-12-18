"""Tests for the JSON ADR prediction interface."""

import json
from pathlib import Path

import pytest
import hashlib
from scripts import predict_adr as cli


EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "adr_booking_example.json"
)


@pytest.fixture
def booking():
    return json.loads(EXAMPLE.read_text(encoding="utf-8-sig"))


@pytest.fixture
def setup_predictor(tmp_path, monkeypatch):
    model = tmp_path / "model.joblib"
    model.write_bytes(b"fixture")
    metadata = {
    "task": "regression",
    "artifact_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
}
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    from src.regression import inference
    from src.app.input_validation import EXPECTED_FEATURES
    from types import SimpleNamespace
    import numpy as np

    class FakePipeline:
        def __init__(self):
            self.named_steps = {
                "preprocess": SimpleNamespace(
                    feature_names_in_=np.array(EXPECTED_FEATURES)
                ),
                "model": object(),
            }

        def predict(self, X):
            assert all(
                value == "0"
                for value in X["IsRepeatedGuest"]
            )
            return np.asarray(X["LeadTime"]) + 50.0

        def fit(self, *args, **kwargs):
            raise AssertionError("Inference must not fit.")

    monkeypatch.setattr(
        inference.joblib, "load", lambda _: FakePipeline()
    )

    def save_input(content, *, bom=False):
        path = tmp_path / "booking.json"
        path.write_text(
            json.dumps(content),
            encoding="utf-8-sig" if bom else "utf-8",
        )
        return path

    return model, save_input


def test_predict_single_booking(booking, setup_predictor):
    model, save = setup_predictor
    assert cli.predict_adr(save(booking), model) == [95.0]


def test_predict_multiple_bookings(booking, setup_predictor):
    model, save = setup_predictor
    second = dict(booking, LeadTime=20)
    assert cli.predict_adr(
        save([booking, second]), model
    ) == [95.0, 70.0]


def test_predict_accepts_utf8_bom(booking, setup_predictor):
    model, save = setup_predictor
    assert cli.predict_adr(
        save(booking, bom=True), model
    ) == [95.0]


def test_rejects_missing_fields(booking, setup_predictor):
    model, save = setup_predictor
    del booking["Meal"]
    with pytest.raises(ValueError, match="Missing"):
        cli.predict_adr(save(booking), model)


def test_rejects_extra_fields(booking, setup_predictor):
    model, save = setup_predictor
    booking["ADR"] = 100
    with pytest.raises(ValueError, match="Unexpected"):
        cli.predict_adr(save(booking), model)


def test_rejects_invalid_numeric(booking, setup_predictor):
    model, save = setup_predictor
    booking["LeadTime"] = "not-a-number"
    with pytest.raises(ValueError):
        cli.predict_adr(save(booking), model)


def test_rejects_missing_model(booking, setup_predictor, tmp_path):
    _, save = setup_predictor
    with pytest.raises(FileNotFoundError):
        cli.predict_adr(
            save(booking),
            tmp_path / "missing.joblib",
        )
