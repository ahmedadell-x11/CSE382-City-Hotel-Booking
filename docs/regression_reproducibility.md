# Regression Reproducibility and Inference

## Overview

The regression task predicts Average Daily Rate (ADR) for City Hotel bookings.

Final model:
- Tuned Random Forest Regressor
- 200 trees, random seed 42
- Original 18 booking features, without PCA
- Fitted using canonical training and validation partitions

## Official Final Test Results

The held-out test was evaluated exactly once on 8,015 bookings.

| Metric | Result |
|---|---:|
| MAE | 10.5619 |
| MSE | 334.6223 |
| RMSE | 18.2927 |
| R2 | 0.8142 |

Official records:
- outputs/regression/selection.json
- outputs/regression/evidence_manifest.json
- outputs/regression/final_test_evaluation.json

Do not repeat final-test evaluation.

## Environment

Use Python 3.12 and install requirements with:

    python -m pip install -r requirements.txt

## Saved Model

Local model path:

    artifacts/regression/final_pipeline.joblib

The fitted model is approximately 580 MB and is excluded from Git.

To reconstruct it on another machine, the H2 dataset and canonical
splits must be available. Verify the frozen selection and evidence
manifest, then use the authorized finalization API to fit the selected
pipeline without accessing the held-out test.

## Predict ADR

Run:

    python -m scripts.predict_adr --input examples/adr_booking_example.json

Expected example prediction: approximately 119.53 ADR units.

## Application Integration

Import the regression adapter:

    from src.regression.inference import predict_adr

Call predict_adr(booking) with a dictionary containing all 18
supervised booking features.

The adapter validates the booking, loads the saved pipeline,
and predicts ADR without retraining.

## Automated Tests

Focused inference tests:

    python -m pytest tests/test_predict_adr.py tests/test_regression_inference.py -q

Full test suite:

    python -m pytest -q --disable-warnings

Last verified: 752 passed, 5 skipped.

## Submission Notes

Keep source code, tests, documentation, sample inputs,
and official JSON records in Git.

Do not include generated .joblib artifacts in the submission ZIP.

The final shared application integration must be verified separately.
Record the final submitted commit SHA in README.md.
