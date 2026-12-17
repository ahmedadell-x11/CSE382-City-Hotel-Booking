# Regression Integration Handoff

## Branch
Regression branch: mokhtar/regression
Shared application branch: hala/eda-app

## Prediction Interface

Import:
    from src.regression.inference import predict_adr

Usage:
    predicted_adr = predict_adr(booking)

The function accepts one booking dictionary or a list of bookings.
Each booking must contain the 18 required supervised features.

Input validation is handled by:
    src.app.input_validation.validate_booking

Example input:
    examples/adr_booking_example.json

Verified example prediction: ADR 119.53.

## Saved Model

Required local artifact:
    artifacts/regression/final_pipeline.joblib

The trained model is approximately 580 MB and excluded from Git.

Reproduction instructions:
    docs/regression_reproducibility.md

## Application Integration

Hala's application already supports the command structure:
    predict --task regression --input

The application owner needs to connect this command to the
regression prediction interface.

Integration must:
- Load booking JSON.
- Validate booking inputs.
- Predict ADR without retraining.
- Handle missing model artifacts and invalid inputs.
- Display predictions clearly.

## Regression Report

Report section:
    docs/regression_report_section.md

Official final-test results:
- MAE: 10.5619
- MSE: 334.6223
- RMSE: 18.2927
- R2: 0.8142

The held-out test was evaluated once and must not be repeated.

## Integration Verification

Last verified full suite:
752 passed, 5 skipped.

Comparison with origin/develop:
No overlapping modified file paths were detected.

Post-merge verification commands:
    python -m pytest -q --disable-warnings
    python -m scripts.predict_adr --input examples/adr_booking_example.json

The shared application's prediction command requires a
separate integration smoke test.

## Remaining Dependencies

- Team-approved merge into develop.
- Shared CLI integration by the application owner.
- Availability of the trained model for demonstration.
- Integration into the final team report.
- Final submission verification.
